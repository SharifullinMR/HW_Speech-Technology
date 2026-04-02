import torch
import torchaudio
import matplotlib.pyplot as plt
from melbanks import LogMelFilterBanks

def test_logmelfilterbanks(signal,sr):
    """
    Тестирование реализации LogMelFilterBanks 
    """

    print(f"SR: {sr}, samples: {signal.shape[1]}")
    
    melspec_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, 
        n_mels=80, 
        n_fft=400, 
        hop_length=160
    )
    melspec = melspec_transform(signal)
    
    logmelbanks_layer = LogMelFilterBanks(
        samplerate=sr, 
        n_mels=80, 
        n_fft=400, 
        hop_length=160
    )
    logmelbanks = logmelbanks_layer(signal)
    

    log_melspec = torch.log(melspec + 1e-6)
    

    assert log_melspec.shape == logmelbanks.shape
    assert torch.allclose(log_melspec, logmelbanks, atol=1e-5)
    print("Asserts passed")
    

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
 
    im1 = axes[0].imshow(
        log_melspec[0].detach().numpy(), 
        aspect='auto', 
        origin='lower', 
        cmap='viridis'
    )
    axes[0].set_title('torchaudio MelSpectrogram (log)')
    axes[0].set_ylabel('Mel Filterbank')
    axes[0].set_xlabel('Frames')
    fig.colorbar(im1, ax=axes[0])
 
    im2 = axes[1].imshow(
        logmelbanks[0].detach().numpy(), 
        aspect='auto', 
        origin='lower', 
        cmap='viridis'
    )
    axes[1].set_title('Custom LogMelFilterBanks')
    axes[1].set_ylabel('Mel Filterbank')
    axes[1].set_xlabel('Frames')
    fig.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig('melspec_comparison.png')
    plt.close()
    print("melspec_comparison.png")
    
    
    return log_melspec, logmelbanks


if __name__ == '__main__':
    sr = 16000
    duration = 2
    t = torch.linspace(0, duration, int(sr * duration))
    signal = torch.sin(2 * 3.14159 * 440 * t).unsqueeze(0)  
    
    print("Тест")
    print("-" * 50)
    
    log_melspec, logmelbanks = test_logmelfilterbanks(signal, sr)