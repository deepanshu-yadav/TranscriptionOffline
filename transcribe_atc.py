"""
ATC Audio Transcription Pipeline
Complete pipeline with VAD, Noise Removal, and Transcription
"""

import os
import numpy as np
import torch
import librosa
import soundfile as sf
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path
import time

# Install required packages:
# pip install torch silero-vad noisereduce openai-whisper librosa soundfile scipy transformers pyannote.audio

import argparse
from transformers import pipeline as hf_pipeline
try:
    import parakeet_lib
except ImportError:
    print("Warning: parakeet_lib not found. Parakeet backend will be unavailable.")
    parakeet_lib = None


class AudioTranscriptionPipeline:
    """
    Complete audio transcription pipeline for noisy ATC recordings
    Includes: VAD -> Noise Removal -> Transcription
    """
    
    def __init__(self, 
                 whisper_model: str = "medium",
                 parakeet_model_dir: Optional[str] = None,
                 backend: str = "whisper", # "whisper" or "parakeet"
                 sample_rate: int = 16000,
                 use_gpu: bool = None):
        """
        Initialize the transcription pipeline
        
        Args:
            whisper_model: Whisper model size or path
            parakeet_model_dir: Directory containing Parakeet ONNX models
            backend: 'whisper' or 'parakeet'
            sample_rate: Target sample rate
            use_gpu: Whether to use GPU
        """
        self.sample_rate = sample_rate
        self.device = self._get_device(use_gpu)
        self.backend = backend
        self.whisper_backend = "openai" 
        
        print(f"Initializing pipeline on device: {self.device}")
        
        # Initialize VAD model (Silero VAD)
        print("Loading VAD model...")
        self.vad_model, self.vad_utils = self._load_vad_model()
        
        if self.backend == "whisper":
            # Initialize Whisper model
            print(f"Loading Whisper model: {whisper_model}")
            if os.path.exists(whisper_model):
                self.whisper_backend = "transformers"
                self.whisper_model = hf_pipeline(
                    "automatic-speech-recognition",
                    model=whisper_model,
                    device=self.device,
                    chunk_length_s=30,
                )
            else:
                self.whisper_backend = "openai"
                import whisper
                self.whisper_model = whisper.load_model(whisper_model, device=self.device)
        elif self.backend == "parakeet":
             print(f"Loading Parakeet model from: {parakeet_model_dir}")
             if not parakeet_lib:
                 raise ImportError("parakeet_lib is missing, cannot use Parakeet backend.")
             if not parakeet_model_dir:
                 raise ValueError("parakeet_model_dir must be provided for Parakeet backend")
             self.parakeet_model = parakeet_lib.ParakeetTranscriber(parakeet_model_dir)
        
        print(f"Pipeline initialized successfully using {self.backend} backend!")
    
    def _get_device(self, use_gpu: Optional[bool]) -> str:
        """Determine which device to use"""
        if use_gpu is None:
            return "cuda" if torch.cuda.is_available() else "cpu"
        return "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
    
    def _load_vad_model(self):
        """Load Silero VAD model from local directory"""
        import os
        from pathlib import Path
        
        # Path to local VAD model
        vad_model_path = Path(__file__).parent / "vad" / "silero_vad.jit"
        
        if not vad_model_path.exists():
            print(f"Warning: Local VAD model not found at {vad_model_path}")
            print("Falling back to torch hub...")
            # Fallback to torch hub if local file not found
            model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                onnx=False,
                trust_repo=True
            )
            return model, utils
        
        print(f"Loading VAD model from local file: {vad_model_path}")
        
        # Load the JIT model
        model = torch.jit.load(str(vad_model_path))
        
        # Define utility functions (these would normally come from torch hub)
        def get_speech_timestamps(audio, model, threshold=0.5, sampling_rate=16000,
                                   min_speech_duration_ms=250, min_silence_duration_ms=100,
                                   window_size_samples=512, speech_pad_ms=30, return_seconds=False):
            """
            Get speech timestamps from audio
            """
            if sampling_rate not in [8000, 16000]:
                raise ValueError('Silero VAD only supports 8000 and 16000 sampling rates')
            
            model.eval()
            
            min_speech_samples = sampling_rate * min_speech_duration_ms / 1000
            min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
            speech_pad_samples = sampling_rate * speech_pad_ms / 1000
            
            audio_length_samples = len(audio)
            
            speech_timestamps = []
            current_speech = {}
            
            # Process audio in chunks
            for current_start_sample in range(0, audio_length_samples, window_size_samples):
                chunk = audio[current_start_sample: current_start_sample + window_size_samples]
                if len(chunk) < window_size_samples:
                    chunk = torch.nn.functional.pad(chunk, (0, window_size_samples - len(chunk)))
                
                speech_prob = model(chunk, sampling_rate).item()
                
                if speech_prob >= threshold:
                    if not current_speech:
                        current_speech['start'] = current_start_sample
                    current_speech['end'] = current_start_sample + window_size_samples
                else:
                    if current_speech:
                        if (current_speech['end'] - current_speech['start']) >= min_speech_samples:
                            current_speech['start'] = max(0, current_speech['start'] - speech_pad_samples)
                            current_speech['end'] = min(audio_length_samples, 
                                                       current_speech['end'] + speech_pad_samples)
                            speech_timestamps.append(current_speech)
                        current_speech = {}
            
            # Handle final speech segment
            if current_speech and (current_speech['end'] - current_speech['start']) >= min_speech_samples:
                current_speech['start'] = max(0, current_speech['start'] - speech_pad_samples)
                current_speech['end'] = min(audio_length_samples, 
                                           current_speech['end'] + speech_pad_samples)
                speech_timestamps.append(current_speech)
            
            # Merge close segments
            if len(speech_timestamps) > 1:
                merged = [speech_timestamps[0]]
                for current in speech_timestamps[1:]:
                    previous = merged[-1]
                    if current['start'] - previous['end'] < min_silence_samples:
                        previous['end'] = current['end']
                    else:
                        merged.append(current)
                speech_timestamps = merged
            
            if return_seconds:
                for timestamp in speech_timestamps:
                    timestamp['start'] = round(timestamp['start'] / sampling_rate, 2)
                    timestamp['end'] = round(timestamp['end'] / sampling_rate, 2)
            
            return speech_timestamps
        
        def read_audio(path, sampling_rate=16000):
            """Read audio file"""
            import soundfile as sf
            audio, sr = sf.read(path)
            if sr != sampling_rate:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=sampling_rate)
            return torch.from_numpy(audio).float()
        
        # Package utils as a tuple (matching torch hub format)
        utils = (get_speech_timestamps, None, read_audio, None, None)
        
        return model, utils
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file and resample to target sample rate
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        print(f"Loading audio from: {audio_path}")
        audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        return audio, sr
    
    def apply_vad(self, 
                  audio: np.ndarray, 
                  threshold: float = 0.5,
                  min_speech_duration_ms: int = 250,
                  min_silence_duration_ms: int = 100) -> List[Dict]:
        """
        Apply Voice Activity Detection to identify speech segments
        
        Args:
            audio: Audio signal
            threshold: VAD confidence threshold (0-1)
            min_speech_duration_ms: Minimum speech segment duration
            min_silence_duration_ms: Minimum silence duration between segments
            
        Returns:
            List of speech segments with timestamps
        """
        print("Applying VAD...")
        
        # Convert to torch tensor
        audio_tensor = torch.from_numpy(audio).float()
        
        # Get speech timestamps
        (get_speech_timestamps, _, read_audio, _, _) = self.vad_utils
        
        speech_timestamps = get_speech_timestamps(
            audio_tensor,
            self.vad_model,
            threshold=threshold,
            sampling_rate=self.sample_rate,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms
        )
        
        print(f"Found {len(speech_timestamps)} speech segments")
        return speech_timestamps
    
    def remove_noise(self, 
                     audio: np.ndarray,
                     stationary: bool = True,
                     prop_decrease: float = 1.0) -> np.ndarray:
        """
        Remove noise from audio using spectral gating
        
        Args:
            audio: Input audio signal
            stationary: Use stationary or non-stationary noise reduction
            prop_decrease: Proportion of noise to reduce (0-1)
            
        Returns:
            Denoised audio signal
        """
        print("Removing noise...")
        
        try:
            import noisereduce as nr
            
            # Apply noise reduction
            denoised_audio = nr.reduce_noise(
                y=audio,
                sr=self.sample_rate,
                stationary=stationary,
                prop_decrease=prop_decrease
            )
            
            return denoised_audio
        except ImportError:
            print("Warning: noisereduce not installed. Skipping noise removal.")
            print("Install with: pip install noisereduce")
            return audio

    def apply_deepfilternet(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply DeepFilterNet for AI-based noise reduction.
        """
        print("Applying DeepFilterNet...")
        try:
            from df.enhance import enhance, init_df, load_audio, save_audio
            import tempfile
            import os
            
            # DeepFilterNet typically expects a file or tensor. 
            # Easiest way to interface with numpy array is via temp file if not matching exactly DF's tensor format, 
            # though DF also provides tensor support. Let's use a tempfile for robust compatibility.
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                temp_path = tmp.name
                
            # Write temp audio
            sf.write(temp_path, audio, self.sample_rate)
            
            # Load DF model
            model, df_state, _ = init_df()  # Loads default model
            
            # Process
            audio_df, _ = load_audio(temp_path, sr=df_state.sr())
            enhanced = enhance(model, df_state, audio_df)
            
            # Save and load back to numpy
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp2:
                out_path = tmp2.name
                
            save_audio(out_path, enhanced, df_state.sr())
            
            # Reload as numpy
            denoised_audio, _ = self.load_audio(out_path)
            
            # Restore volume scale to prevent feeble output (normalize to [-0.9, 0.9])
            denoised_audio = denoised_audio.astype(np.float32)
            max_val = np.max(np.abs(denoised_audio))
            if max_val > 0:
                denoised_audio = (denoised_audio / max_val) * 0.9
                    
            # Cleanup
            os.remove(temp_path)
            os.remove(out_path)
            
            return denoised_audio
            
        except ImportError:
            print("Warning: deepfilternet not installed. Skipping DeepFilterNet.")
            print("Install with: pip install deepfilternet")
            return audio
        except Exception as e:
            print(f"Error applying DeepFilterNet: {e}")
            return audio

    def apply_bandpass_filter(self, 
                            audio: np.ndarray, 
                            lowcut: float = 300.0, 
                            highcut: float = 3400.0, 
                            order: int = 5) -> np.ndarray:
        """
        Apply Bandpass Filter (Butterworth) to keep frequencies relevant for human speech.
        Automatically switches to high-pass or low-pass if one bound is outside the Nyquist range.
        """
        try:
            from scipy.signal import butter, lfilter
            
            nyq = 0.5 * self.sample_rate
            
            # Determine filter type based on bounds
            use_low = (lowcut > 0)
            use_high = (highcut < nyq)
            
            if not use_low and not use_high:
                print("Skipping filter: both lowcut and highcut are outside bounds.")
                return audio
            
            if use_low and use_high:
                # Normal bandpass
                print(f"Applying Bandpass Filter ({lowcut}Hz - {highcut}Hz)...")
                low = lowcut / nyq
                high = highcut / nyq
                b, a = butter(order, [low, high], btype='band')
            elif use_low:
                # High-pass only
                print(f"Applying High-pass Filter (>{lowcut}Hz) as highcut={highcut}Hz is at/above Nyquist ({nyq}Hz)...")
                low = lowcut / nyq
                b, a = butter(order, low, btype='high')
            else:
                # Low-pass only
                print(f"Applying Low-pass Filter (<{highcut}Hz) as lowcut={lowcut}Hz is at/below 0...")
                high = highcut / nyq
                b, a = butter(order, high, btype='low')
                
            filtered_audio = lfilter(b, a, audio)
            return filtered_audio
        except ImportError:
            print("Warning: scipy not installed. Skipping bandpass filter.")
            return audio
        except Exception as e:
            print(f"Error applying bandpass filter: {e}")
            return audio

    
    def extract_speech_segments(self, 
                                audio: np.ndarray,
                                speech_timestamps: List[Dict]) -> np.ndarray:
        """
        Extract only speech segments from audio based on VAD results
        
        Args:
            audio: Full audio signal
            speech_timestamps: List of speech segment timestamps
            
        Returns:
            Audio containing only speech segments
        """
        if not speech_timestamps:
            print("Warning: No speech detected, returning original audio")
            return audio
        
        # Extract and concatenate speech segments
        speech_segments = []
        for segment in speech_timestamps:
            start = int(segment['start'])
            end = int(segment['end'])
            speech_segments.append(audio[start:end])
        
        # Concatenate all speech segments
        speech_only = np.concatenate(speech_segments)
        
        duration_original = len(audio) / self.sample_rate
        duration_speech = len(speech_only) / self.sample_rate
        
        print(f"Extracted {duration_speech:.2f}s of speech from {duration_original:.2f}s audio")
        
        return speech_only
    
    def transcribe(self, 
                   audio: np.ndarray,
                   language: str = "en",
                   task: str = "transcribe") -> Dict:
        """
        Transcribe audio using Whisper
        
        Args:
            audio: Audio signal to transcribe
            language: Language code (e.g., 'en', 'es')
            task: 'transcribe' or 'translate'
            
        Returns:
            Transcription result dictionary
        """
        print(f"Transcribing audio with {self.backend} backend...")
        
        if self.backend == "parakeet":
             text = self.parakeet_model.transcribe(audio, sample_rate=self.sample_rate)
             # Parakeet lib currently returns just text. We can stub segments.
             return {
                 "text": text,
                 "segments": [], # Parakeet implementation right now doesn't timestamp
                 "language": language
             }

        elif self.whisper_backend == "transformers":
             # Transformers pipeline expects numpy array or path
             # We pass the numpy array directly
             result = self.whisper_model(
                 audio, 
                 return_timestamps=True,
                 generate_kwargs={"language": language}
             )
             # Normalize output to match openai-whisper format
             # transformers returns 'chunks' with 'timestamp': (start, end)
             # openai-whisper returns 'segments' with 'start', 'end'
             segments = []
             if "chunks" in result:
                 for chunk in result["chunks"]:
                     start, end = chunk.get("timestamp", (None, None))
                     segments.append({
                         "text": chunk["text"],
                         "start": start,
                         "end": end
                     })
             return {
                 "text": result["text"],
                 "segments": segments,
                 "language": language 
             }
        else:
            # Whisper expects float32 audio normalized to [-1, 1]
            audio = audio.astype(np.float32)
            if audio.max() > 1.0 or audio.min() < -1.0:
                audio = audio / np.abs(audio).max()
            
            # Transcribe
            result = self.whisper_model.transcribe(
                audio,
                language=language,
                task=task,
                fp16=False  # Disable FP16 for CPU compatibility
            )
            
            return result
    
    def process_audio(self,
                      audio_path: str,
                      apply_vad: bool = True,
                      apply_noise_removal: bool = True,
                      vad_threshold: float = 0.5,
                      noise_reduction: float = 1.0,
                      language: str = "en",
                      save_intermediate: bool = False,
                      output_dir: Optional[str] = None) -> Dict:
        """
        Complete pipeline: Load -> Denoise -> VAD -> Transcribe
        """
        start_time = time.time()
        
        # Load audio
        audio, sr = self.load_audio(audio_path)
        
        # Apply Global Noise Removal (Bandpass + Spectral Gating)
        if apply_noise_removal:
            print("Applying global noise removal...")
            # 1. Bandpass Filter (Widened: 100Hz - 8000Hz)
            audio = self.apply_bandpass_filter(audio, lowcut=100.0, highcut=8000.0)
            
            # 2. Spectral Gating (noisereduce)
            # Use prop_decrease=0.75 for safer reduction
            audio = self.remove_noise(audio, prop_decrease=0.75)
            
            if save_intermediate and output_dir:
                os.makedirs(output_dir, exist_ok=True)
                denoised_path = os.path.join(output_dir, "denoised_full.wav")
                sf.write(denoised_path, audio, self.sample_rate)
                print(f"Saved global denoised audio: {denoised_path}")
        
        # Apply VAD
        speech_timestamps = None
        if apply_vad:
            speech_timestamps = self.apply_vad(audio, threshold=vad_threshold)
            audio = self.extract_speech_segments(audio, speech_timestamps)
            
            if save_intermediate and output_dir:
                os.makedirs(output_dir, exist_ok=True)
                vad_path = os.path.join(output_dir, "after_vad.wav")
                sf.write(vad_path, audio, self.sample_rate)
                print(f"Saved VAD output: {vad_path}")
        
        # Noise removal already applied globally, but if we skipped it earlier (logic check)...
        # Actually it's cleaner to apply it once. 
        # If we didn't apply noise removal globally, we shouldn't apply it here either to be consistent?
        # Using the audio buffer which is already denoised if requested.
        
        # Transcribe
        result = self.transcribe(audio, language=language)
        
        # Prepare output
        output = {
            "text": result["text"],
            "segments": result.get("segments", []),
            "language": result["language"],
            "processing_time_seconds": time.time() - start_time,
            "speech_duration_seconds": len(audio) / self.sample_rate if apply_vad else None,
            "vad_enabled": apply_vad,
            "noise_removal_enabled": apply_noise_removal
        }
        
        print(f"\nTranscription complete in {time.time() - start_time:.2f}s")
        print(f"Transcribed text: {result['text'][:100]}...")
        return output

    def process_audio_steps(self,
                            audio_path: str,
                            apply_bandpass: bool = False,
                            apply_spectral_noise_reduction: bool = False,
                            apply_deepfilternet: bool = False,
                            apply_vad: bool = False,
                            vad_threshold: float = 0.5,
                            noise_reduction_prop: float = 0.75,
                            output_dir: str = "output/testing") -> Dict:
        """
        Run the pipeline step-by-step for testing and return paths to the intermediate files.
        """
        os.makedirs(output_dir, exist_ok=True)
        results = {}
        
        # 1. Original
        audio, sr = self.load_audio(audio_path)
        orig_path = os.path.join(output_dir, "step_0_original.wav")
        sf.write(orig_path, audio, sr)
        results['original'] = orig_path
        
        current_audio = audio
        
        # 2. Bandpass Filter
        if apply_bandpass:
            current_audio = self.apply_bandpass_filter(current_audio, lowcut=300.0, highcut=3400.0)
            bp_path = os.path.join(output_dir, "step_1_bandpass.wav")
            sf.write(bp_path, current_audio, sr)
            results['bandpass'] = bp_path
            
        # 3. Spectral Noise Reduction
        if apply_spectral_noise_reduction:
            current_audio = self.remove_noise(current_audio, prop_decrease=noise_reduction_prop)
            snr_path = os.path.join(output_dir, "step_2_spectral_nr.wav")
            sf.write(snr_path, current_audio, sr)
            results['spectral_nr'] = snr_path
            
        # 4. DeepFilterNet
        if apply_deepfilternet:
            current_audio = self.apply_deepfilternet(current_audio)
            df_path = os.path.join(output_dir, "step_3_deepfilternet.wav")
            sf.write(df_path, current_audio, sr)
            results['deepfilternet'] = df_path
            
        # 5. VAD
        if apply_vad:
            speech_timestamps = self.apply_vad(current_audio, threshold=vad_threshold)
            current_audio = self.extract_speech_segments(current_audio, speech_timestamps)
            vad_path = os.path.join(output_dir, "step_4_vad.wav")
            sf.write(vad_path, current_audio, sr)
            results['vad'] = vad_path
            
        # 6. Transcribe final processed audio
        transcription_result = self.transcribe(current_audio)
        results['transcription'] = transcription_result.get('text', '')
            
        return results
    
    def save_transcription(self, result: Dict, output_path: str):
        """Save transcription result to JSON file"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Saved transcription to: {output_path}")


def main():
    """CLI usage of the pipeline"""
    parser = argparse.ArgumentParser(description="ATC Audio Transcription Pipeline")
    parser.add_argument("audio_file", help="Path to input audio file")
    parser.add_argument("--model", default="base", help="Whisper model name or path to local HF model")
    parser.add_argument("--output_dir", default="output", help="Directory to save output")
    parser.add_argument("--no_vad", action="store_true", help="Disable VAD")
    parser.add_argument("--no_noise_removal", action="store_true", help="Disable noise removal")
    parser.add_argument("--vad_threshold", type=float, default=0.5, help="VAD threshold")
    parser.add_argument("--noise_reduction", type=float, default=1.0, help="Noise reduction amount")
    parser.add_argument("--language", default="en", help="Language code")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = AudioTranscriptionPipeline(
        whisper_model=args.model,
        sample_rate=16000,
        use_gpu=None
    )
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    result = pipeline.process_audio(
        audio_path=args.audio_file,
        apply_vad=not args.no_vad,
        apply_noise_removal=not args.no_noise_removal,
        vad_threshold=args.vad_threshold,
        noise_reduction=args.noise_reduction,
        language=args.language,
        save_intermediate=True,
        output_dir=args.output_dir
    )
    
    # Save transcription
    output_path = os.path.join(args.output_dir, f"{Path(args.audio_file).stem}_transcription.json")
    pipeline.save_transcription(result, output_path)
    
    return result


if __name__ == "__main__":
    main()