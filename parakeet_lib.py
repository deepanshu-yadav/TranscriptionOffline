#!/usr/bin/env python3
"""
Parakeet Transcription Module
Provides a reusable interface for Parakeet ONNX-based speech transcription
"""

from pathlib import Path
from typing import Optional
import numpy as np
import onnxruntime as ort
import soundfile as sf
import librosa
import torch
import kaldi_native_fbank as knf


def create_fbank():
    """Create filterbank feature extractor"""
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.remove_dc_offset = False
    opts.frame_opts.window_type = "hann"

    opts.mel_opts.low_freq = 0
    opts.mel_opts.num_bins = 128
    opts.mel_opts.is_librosa = True

    fbank = knf.OnlineFbank(opts)
    return fbank


def compute_features(audio, fbank):
    """Compute filterbank features from audio"""
    assert len(audio.shape) == 1, audio.shape
    fbank.accept_waveform(16000, audio)
    ans = []
    processed = 0
    while processed < fbank.num_frames_ready:
        ans.append(np.array(fbank.get_frame(processed)))
        processed += 1
    ans = np.stack(ans)
    return ans


class OnnxModel:
    """ONNX-based Parakeet model wrapper"""
    
    def __init__(self, encoder: str, decoder: str, joiner: str):
        self.init_encoder(encoder)
        self.init_decoder(decoder)
        self.init_joiner(joiner)

    def init_encoder(self, encoder):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = 1

        self.encoder = ort.InferenceSession(
            encoder,
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )

        meta = self.encoder.get_modelmeta().custom_metadata_map
        self.normalize_type = meta["normalize_type"]

        self.pred_rnn_layers = int(meta["pred_rnn_layers"])
        self.pred_hidden = int(meta["pred_hidden"])

    def init_decoder(self, decoder):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = 1

        self.decoder = ort.InferenceSession(
            decoder,
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )

    def init_joiner(self, joiner):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = 1

        self.joiner = ort.InferenceSession(
            joiner,
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )

    def get_decoder_state(self):
        batch_size = 1
        state0 = torch.zeros(self.pred_rnn_layers, batch_size, self.pred_hidden).numpy()
        state1 = torch.zeros(self.pred_rnn_layers, batch_size, self.pred_hidden).numpy()
        return state0, state1

    def run_encoder(self, x: np.ndarray):
        # x: (T, C)
        x = torch.from_numpy(x)
        x = x.t().unsqueeze(0)
        # x: [1, C, T]
        x_lens = torch.tensor([x.shape[-1]], dtype=torch.int64)

        (encoder_out, out_len) = self.encoder.run(
            [
                self.encoder.get_outputs()[0].name,
                self.encoder.get_outputs()[1].name,
            ],
            {
                self.encoder.get_inputs()[0].name: x.numpy(),
                self.encoder.get_inputs()[1].name: x_lens.numpy(),
            },
        )
        return encoder_out

    def run_decoder(self, token: int, state0: np.ndarray, state1: np.ndarray):
        target = torch.tensor([[token]], dtype=torch.int32).numpy()
        target_len = torch.tensor([1], dtype=torch.int32).numpy()

        (decoder_out, decoder_out_length, state0_next, state1_next) = self.decoder.run(
            [
                self.decoder.get_outputs()[0].name,
                self.decoder.get_outputs()[1].name,
                self.decoder.get_outputs()[2].name,
                self.decoder.get_outputs()[3].name,
            ],
            {
                self.decoder.get_inputs()[0].name: target,
                self.decoder.get_inputs()[1].name: target_len,
                self.decoder.get_inputs()[2].name: state0,
                self.decoder.get_inputs()[3].name: state1,
            },
        )
        return decoder_out, state0_next, state1_next

    def run_joiner(self, encoder_out: np.ndarray, decoder_out: np.ndarray):
        # encoder_out: [batch_size,  dim, 1]
        # decoder_out: [batch_size,  dim, 1]
        logit = self.joiner.run(
            [
                self.joiner.get_outputs()[0].name,
            ],
            {
                self.joiner.get_inputs()[0].name: encoder_out,
                self.joiner.get_inputs()[1].name: decoder_out,
            },
        )[0]
        # logit: [batch_size, 1, 1, vocab_size]
        return logit


class ParakeetTranscriber:
    """
    Main Parakeet transcription interface
    Model paths are fixed, but accepts audio input as parameter
    """
    
    def __init__(self, model_dir: str = "float16_onnx"):
        """
        Initialize Parakeet transcriber
        
        Args:
            model_dir: Directory containing ONNX models (default: float16_onnx)
        """
        self.model_dir = Path(model_dir)
        
        # Fixed model paths
        self.enc_path = self.model_dir / "encoder.onnx"
        self.dec_path = self.model_dir / "decoder.onnx"
        self.joiner_path = self.model_dir / "joiner.onnx"
        self.tokens_path = self.model_dir / "tokens.txt"
        
        # Validate model files exist
        self._validate_models()
        
        # Load model
        print(f"Loading Parakeet model from: {self.model_dir}")
        self.model = OnnxModel(
            str(self.enc_path), 
            str(self.dec_path), 
            str(self.joiner_path)
        )
        
        # Load tokens
        self.id2token = self._load_tokens()
        self.vocab_size = len(self.id2token)
        
        print(f"Parakeet model loaded successfully (vocab size: {self.vocab_size})")
    
    def _validate_models(self):
        """Validate that all required model files exist"""
        required_files = [self.enc_path, self.dec_path, self.joiner_path, self.tokens_path]
        for file_path in required_files:
            if not file_path.is_file():
                raise FileNotFoundError(f"Required model file not found: {file_path}")
    
    def _load_tokens(self):
        """Load token vocabulary"""
        id2token = dict()
        with open(self.tokens_path, encoding="utf-8") as f:
            for line in f:
                t, idx = line.split()
                id2token[int(idx)] = t
        return id2token
    
    def _load_and_preprocess_audio(self, audio_file: str, sample_rate: int = 16000):
        """
        Load and preprocess audio file
        
        Args:
            audio_file: Path to audio file or numpy array
            sample_rate: Target sample rate (default: 16000)
            
        Returns:
            Preprocessed audio as numpy array
        """
        if isinstance(audio_file, str):
            # Load from file
            audio, sr = sf.read(audio_file, dtype="float32", always_2d=True)
            audio = audio[:, 0]  # only use the first channel
            
            # Resample if needed
            if sr != sample_rate:
                audio = librosa.resample(
                    audio,
                    orig_sr=sr,
                    target_sr=sample_rate,
                )
        elif isinstance(audio_file, np.ndarray):
            # Use provided numpy array directly
            audio = audio_file
            if len(audio.shape) > 1:
                audio = audio[:, 0]  # Take first channel if stereo
        else:
            raise ValueError("audio_file must be a file path string or numpy array")
        
        # Add tail padding (2 seconds)
        tail_padding = np.zeros(sample_rate * 2)
        audio = np.concatenate([audio, tail_padding])
        
        return audio
    
    def transcribe(self, audio_input, sample_rate: int = 16000) -> str:
        """
        Transcribe audio file or numpy array
        
        Args:
            audio_input: Path to audio file (str) or audio numpy array
            sample_rate: Sample rate of the audio (default: 16000)
            
        Returns:
            Transcribed text as string
        """
        # Load and preprocess audio
        audio = self._load_and_preprocess_audio(audio_input, sample_rate)
        
        # Create fbank features
        fbank = create_fbank()
        features = compute_features(audio, fbank)
        
        # Normalize features if needed
        if self.model.normalize_type != "":
            assert self.model.normalize_type == "per_feature", self.model.normalize_type
            features = torch.from_numpy(features)
            mean = features.mean(dim=0, keepdims=True)
            stddev = features.std(dim=0, keepdims=True) + 1e-5
            features = (features - mean) / stddev
            features = features.numpy()
        
        # Run encoder
        encoder_out = self.model.run_encoder(features)
        
        # Initialize decoder
        blank = self.vocab_size - 1
        ans = [blank]
        state0, state1 = self.model.get_decoder_state()
        decoder_out, state0_next, state1_next = self.model.run_decoder(ans[-1], state0, state1)
        
        # Decode
        t = 0
        while t < encoder_out.shape[2]:
            encoder_out_t = encoder_out[:, :, t : t + 1]
            logits = self.model.run_joiner(encoder_out_t, decoder_out)
            logits = torch.from_numpy(logits)
            logits = logits.squeeze()

            token_logits = logits[:self.vocab_size]
            duration_logits = logits[self.vocab_size:]

            idx = torch.argmax(token_logits, dim=-1).item()
            skip = torch.argmax(duration_logits, dim=-1).item()
            if skip == 0:
                skip = 1

            if idx != blank:
                ans.append(idx)
                state0 = state0_next
                state1 = state1_next
                decoder_out, state0_next, state1_next = self.model.run_decoder(
                    ans[-1], state0, state1
                )
            t += skip
        
        # Convert tokens to text
        ans = ans[1:]  # remove the first blank
        tokens = [self.id2token[i] for i in ans]
        underline = "▁"
        text = "".join(tokens).replace(underline, " ").strip()
        
        return text
