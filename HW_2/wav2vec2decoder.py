import math
from typing import List, Tuple
from collections import defaultdict
import kenlm
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC


# ---------------------------------------------------------------------------
# Provided utility — do NOT modify
# ---------------------------------------------------------------------------

def _log_add(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == float('-inf'):
        return b
    if b == float('-inf'):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class Wav2Vec2Decoder:
    def __init__(
            self,
            model_name="facebook/wav2vec2-base-100h",
            lm_model_path="lm/3-gram.pruned.1e-7.arpa.gz",
            beam_width=3,
            alpha=1.0,
            beta=1.0,
            temperature=1.0,
        ):
        """
        Args:
            model_name (str): Pretrained Wav2Vec2 model from HuggingFace.
            lm_model_path (str): Path to a KenLM .arpa/.arpa.gz model.
                Pass None to disable LM (Tasks 1–3).
            beam_width (int): Number of hypotheses kept during beam search.
            alpha (float): LM weight used in shallow fusion and rescoring.
                score = log_p_acoustic + alpha * log_p_lm + beta * num_words
            beta (float): Word insertion bonus (see above).
            temperature (float): Scales acoustic logits before softmax.
                T < 1 sharpens the distribution (model more confident).
                T > 1 flattens it (model less confident, giving LM more
                influence). T = 1.0 leaves logits unchanged.
        """
        # Interact with processor/model ONLY here and in decode() to obtain
        # logits — no further model calls are allowed anywhere else.
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name)

        self.vocab = {i: c for c, i in self.processor.tokenizer.get_vocab().items()}
        self.blank_token_id = self.processor.tokenizer.pad_token_id
        self.word_delimiter = self.processor.tokenizer.word_delimiter_token
        self.beam_width = beam_width
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature
        self.lm_model = kenlm.Model(lm_model_path) if lm_model_path else None

    # -----------------------------------------------------------------------
    # Provided utility — do NOT modify
    # -----------------------------------------------------------------------

    def _ids_to_text(self, token_ids: List[int]) -> str:
        """Convert a list of token IDs to a decoded string."""
        text = ''.join(self.vocab[i] for i in token_ids)
        return text.replace(self.word_delimiter, ' ').strip().lower()

    # -----------------------------------------------------------------------
    # Tasks 1–4: implement the methods below
    # -----------------------------------------------------------------------

    def greedy_decode(self, logits: torch.Tensor) -> str:
        """
        Perform greedy decoding (find best CTC path).

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V).

        Returns:
            str: Decoded transcript.
        """
        log_probs = torch.log_softmax(logits, dim=-1)
    
        predicted_ids = torch.argmax(log_probs, dim=-1).tolist()
    
        previous_id = self.blank_token_id
        decoded_ids = []
    
        for token_id in predicted_ids:
            if token_id != previous_id and token_id != self.blank_token_id:
                decoded_ids.append(token_id)
            previous_id = token_id
    
        return self._ids_to_text(decoded_ids)
    def beam_search_decode(self, logits: torch.Tensor, return_beams: bool = False):
        """
        Perform beam search decoding (no LM).

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V), where
                T - number of time steps and
                V - vocabulary size.
            return_beams (bool): Return all beam hypotheses for second-pass
                LM rescoring.

        Returns:
            Union[str, List[Tuple[List[int], float]]]:
                str - best decoded transcript (if return_beams=False).
                List[Tuple[List[int], float]] - list of (token_ids, log_prob)
                    tuples sorted best-first (if return_beams=True).
        """
        log_probs = torch.log_softmax(logits, dim=-1)
        T, V = log_probs.shape

        beams = {(): {"pb": 0.0, "pnb": float("-inf")}}

        for t in range(T):
            probs_t = log_probs[t].tolist()
            new_beams = defaultdict(lambda: {"pb": float("-inf"), "pnb": float("-inf")})

            for beam, scores in beams.items():
                for token_id, log_prob in enumerate(probs_t):
                    is_repeat = (beam and beam[-1] == token_id)

                    if token_id == self.blank_token_id:
                        total = _log_add(scores["pb"], scores["pnb"])
                        new_beams[beam]["pb"] = _log_add(
                            new_beams[beam]["pb"], 
                            total + log_prob
                        )
                    else:
                        if is_repeat:
                            new_beams[beam]["pnb"] = _log_add(
                                new_beams[beam]["pnb"],
                                scores["pnb"] + log_prob
                            )
                        else:
                            total = _log_add(scores["pb"], scores["pnb"])
                            new_beam = beam + (token_id,)
                            new_beams[new_beam]["pnb"] = _log_add(
                                new_beams[new_beam]["pnb"],
                                total + log_prob
                            )

            sorted_beams = sorted(
                new_beams.items(),
                key=lambda x: _log_add(x[1]["pb"], x[1]["pnb"]),
                reverse=True
            )
            beams = dict(sorted_beams[:self.beam_width])

        if not return_beams:
            best_beam = max(beams.items(), key=lambda x: _log_add(x[1]["pb"], x[1]["pnb"]))
            best_ids = best_beam[0]
            return self._ids_to_text(list(best_ids))
        else:
            return [
                (list(beam), _log_add(scores["pb"], scores["pnb"]))
                for beam, scores in beams.items()
            ]  
    
    def beam_search_with_lm(self, logits: torch.Tensor) -> str:
        """
        Perform beam search decoding with shallow LM fusion.

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V), where
                T - number of time steps and
                V - vocabulary size.

        Returns:
            str: Decoded transcript.
        """
        if not self.lm_model:
            raise ValueError("KenLM model required for LM shallow fusion")

        log_probs = torch.log_softmax(logits, dim=-1)
        time_steps, vocab_size = log_probs.shape
    
        
        initial_lm_state = kenlm.State()
        self.lm_model.BeginSentenceWrite(initial_lm_state)
    
   
        beams = {tuple(): (0.0, float('-inf'), initial_lm_state, 0.0, 0)}
    
        for t in range(time_steps):
            new_beams = {}
            frame_probs = log_probs[t].cpu().numpy()
        
            for token_seq, (p_blank, p_non_blank, lm_state, lm_score, word_cnt) in beams.items():
                p_total = _log_add(p_blank, p_non_blank)
            
                for token_id, token_prob in enumerate(frame_probs):
             
                    if token_id == self.blank_token_id:
                        new_seq = token_seq
                        new_blank = p_total + token_prob
                        new_non_blank = float('-inf')
                        new_lm_state = lm_state
                        new_lm_score = lm_score
                        new_word_cnt = word_cnt
                
          
                    elif len(token_seq) > 0 and token_seq[-1] == token_id:
                   
                        new_seq = token_seq
                        new_blank = float('-inf')
                        new_non_blank = p_non_blank + token_prob
                        new_lm_state = lm_state
                        new_lm_score = lm_score
                        new_word_cnt = word_cnt
                    
                 
                        combined = new_non_blank + self.alpha * new_lm_score + self.beta * new_word_cnt
                        if new_seq in new_beams:
                            ex = new_beams[new_seq]
                            ex_combined = _log_add(ex[0], ex[1]) + self.alpha * ex[3] + self.beta * ex[4]
                            if combined > ex_combined:
                                new_beams[new_seq] = (new_blank, new_non_blank, new_lm_state, new_lm_score, new_word_cnt)
                            else:
                                merged_non_blank = _log_add(ex[1], new_non_blank)
                                new_beams[new_seq] = (ex[0], merged_non_blank, ex[2], ex[3], ex[4])
                        else:
                            new_beams[new_seq] = (new_blank, new_non_blank, new_lm_state, new_lm_score, new_word_cnt)
                    
                  
                        if p_blank > float('-inf'):
                            char = self.vocab[token_id]
                            next_state = kenlm.State()
                            char_score = self.lm_model.BaseScore(lm_state, char, next_state)

                            new_seq = token_seq + (token_id,)
                            new_blank = float('-inf')
                            new_non_blank = p_blank + token_prob
                            new_lm_state = next_state
                            new_lm_score = lm_score + char_score
                            new_word_cnt = word_cnt + (1 if char == self.word_delimiter else 0)
                    
                        else:
                            continue  
              
                    else:
                        char = self.vocab[token_id]
                        next_state = kenlm.State()
                        char_score = self.lm_model.BaseScore(lm_state, char, next_state)
                    
                        new_seq = token_seq + (token_id,)
                        new_blank = float('-inf')
                        new_non_blank = p_total + token_prob
                        new_lm_state = next_state
                        new_lm_score = lm_score + char_score
                        new_word_cnt = word_cnt + (1 if char == self.word_delimiter else 0)
                
                 
                    if token_id != self.blank_token_id and not (len(token_seq) > 0 and token_seq[-1] == token_id):
                        combined = new_non_blank + self.alpha * new_lm_score + self.beta * new_word_cnt
                        if new_seq in new_beams:
                            ex_blank, ex_non_blank, ex_state, ex_score, ex_cnt = new_beams[new_seq]
                            ex_combined = _log_add(ex_blank, ex_non_blank) + self.alpha * ex_score + self.beta * ex_cnt
                            if combined > ex_combined:
                                new_beams[new_seq] = (new_blank, new_non_blank, new_lm_state, new_lm_score, new_word_cnt)
                            else:
                                merged_non_blank = _log_add(ex_non_blank, new_non_blank)
                                new_beams[new_seq] = (ex_blank, merged_non_blank, ex_state, ex_score, ex_cnt)
                        else:
                            new_beams[new_seq] = (new_blank, new_non_blank, new_lm_state, new_lm_score, new_word_cnt)
        
     
            scored = [(seq, (p_b, p_nb, state, score, cnt)) for seq, (p_b, p_nb, state, score, cnt) in new_beams.items()]
            scored.sort(key=lambda x: _log_add(x[1][0], x[1][1]) + self.alpha * x[1][3] + self.beta * x[1][4], reverse=True)
            beams = {seq: (p_b, p_nb, state, score, cnt) for seq, (p_b, p_nb, state, score, cnt) in scored[:self.beam_width]}
    
     
        best_seq = None
        best_total = float('-inf')
        for seq, (p_b, p_nb, _, score, cnt) in beams.items():
            total = _log_add(p_b, p_nb) + self.alpha * score + self.beta * cnt
            if total > best_total:
                best_total = total
                best_seq = seq
    
        return self._ids_to_text(list(best_seq))


    def lm_rescore(self, beams: List[Tuple[List[int], float]]) -> str:
        """
        Perform second-pass LM rescoring on beam search outputs.

        Args:
            beams (List[Tuple[List[int], float]]): List of (token_ids, acoustic_log_prob)
                tuples from beam_search_decode(logits, return_beams=True).

        Returns:
            str: Best rescored transcript.
        """
        if not self.lm_model:
            raise ValueError("KenLM model required for LM rescoring")
    
        best_score = float('-inf')
        best_tokens = None
    
        for token_sequence, acoustic_score in beams:
  
            hypothesis_text = self._ids_to_text(token_sequence)

            lm_log10_score = self.lm_model.score(hypothesis_text, bos=True, eos=False)
            lm_natural_score = lm_log10_score * math.log(10)
        
            word_count = len(hypothesis_text.strip().split()) if hypothesis_text.strip() else 0
        
            total_score = acoustic_score + self.alpha * lm_natural_score + self.beta * word_count
        
            if total_score > best_score:
                best_score = total_score
                best_tokens = token_sequence
    
        return self._ids_to_text(best_tokens)

    # -----------------------------------------------------------------------
    # Provided — do NOT modify
    # -----------------------------------------------------------------------

    def decode(self, audio_input: torch.Tensor, method: str = "greedy") -> str:
        """
        Run the full decoding pipeline on a raw audio tensor.

        Args:
            audio_input (torch.Tensor): 1-D or 2-D audio waveform at 16 kHz.
            method (str): One of "greedy", "beam", "beam_lm", "beam_lm_rescore".

        Returns:
            str: Decoded transcript (lowercase).
        """
        inputs = self.processor(audio_input, return_tensors="pt", sampling_rate=16000)
        with torch.no_grad():
            logits = self.model(inputs.input_values.squeeze(0)).logits[0]

        # Temperature scaling (Task 3): flatten/sharpen the distribution
        # before log_softmax.  T=1.0 is a no-op.  Your decoders must call
        # torch.log_softmax on the logits they receive — do not call it here.
        logits = logits / self.temperature

        if method == "greedy":
            return self.greedy_decode(logits)
        elif method == "beam":
            return self.beam_search_decode(logits)
        elif method == "beam_lm":
            return self.beam_search_with_lm(logits)
        elif method == "beam_lm_rescore":
            beams = self.beam_search_decode(logits, return_beams=True)
            return self.lm_rescore(beams)
        else:
            raise ValueError(
                f"Unknown method '{method}'. "
                "Choose one of: 'greedy', 'beam', 'beam_lm', 'beam_lm_rescore'."
            )


# ---------------------------------------------------------------------------
# Quick debug helper — run this file directly to sanity-check your decoder
# on the provided examples/ clips before evaluating on the full test sets.
# ---------------------------------------------------------------------------

def test(decoder: Wav2Vec2Decoder, audio_path: str, reference: str) -> None:
    import jiwer

    audio_input, sr = torchaudio.load(audio_path)
    assert sr == 16000, f"Expected 16 kHz, got {sr} Hz for {audio_path}"

    print("=" * 60)
    print(f"REF : {reference}")

    for method in ["greedy", "beam", "beam_lm", "beam_lm_rescore"]:
        try:
            hyp = decoder.decode(audio_input, method=method)
        except NotImplementedError:
            print(f"  [{method}] not yet implemented")
            continue
        except ValueError as e:
            print(f"  [{method}] skipped ({e})")
            continue
        cer = jiwer.cer(reference, hyp)
        wer = jiwer.wer(reference, hyp)
        print(f"  [{method}] {hyp}")
        print(f"           WER={wer:.2%}  CER={cer:.2%}")


if __name__ == "__main__":
    # Reference transcripts are lowercase to match the evaluation manifests.
    # examples/ clips are for quick debugging only — use data/librispeech_test_other/
    # and data/earnings22_test/ for all reported metrics.
    test_samples = [
        ("examples/sample1.wav", "if you are generous here is a fitting opportunity for the exercise of your magnanimity if you are proud here am i your rival ready to acknowledge myself your debtor for an act of the most noble forbearance"),
        ("examples/sample2.wav", "and if any of the other cops had private rackets of their own izzy was undoubtedly the man to find it out and use the information with a beat such as that even going halves and with all the graft to the upper brackets he'd still be able to make his pile in a matter of months"),
        ("examples/sample3.wav", "guess a man gets used to anything hell maybe i can hire some bums to sit around and whoop it up when the ships come in and bill this as a real old martian den of sin"),
        ("examples/sample4.wav", "it was a tune they had all heard hundreds of times so there was no difficulty in turning out a passable imitation of it to the improvised strains of i didn't want to do it the prisoner strode forth to freedom"),
        ("examples/sample5.wav", "marguerite tired out with this long confession threw herself back on the sofa and to stifle a slight cough put up her handkerchief to her lips and from that to her eyes"),
        ("examples/sample6.wav", "at this time all participants are in a listen only mode"),
        ("examples/sample7.wav", "the increase was mainly attributable to the net increase in the average size of our fleets"),
        ("examples/sample8.wav", "operating surplus is a non cap financial measure which is defined as fully in our press release"),
    ]

    decoder = Wav2Vec2Decoder(lm_model_path=None)  # set lm_model_path for Tasks 4+

    for audio_path, reference in test_samples:
        test(decoder, audio_path, reference)
