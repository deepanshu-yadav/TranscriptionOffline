"""
Extract audio (WAV) and transcription (TXT) files from a parquet dataset.

This script reads a parquet file containing 'audio' and 'text' columns,
extracts each audio sample as a WAV file, and saves the corresponding
transcription as a TXT file.
"""

import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def extract_parquet_data(
    parquet_path: str,
    output_dir: str = "extracted_data",
    audio_subdir: str = "audio",
    text_subdir: str = "transcriptions"
) -> None:
    """
    Extract audio and transcription data from a parquet file.

    Args:
        parquet_path (str): Path to the input parquet file.
        output_dir (str): Base directory for extracted files.
        audio_subdir (str): Subdirectory name for audio files.
        text_subdir (str): Subdirectory name for transcription files.

    Raises:
        FileNotFoundError: If the parquet file does not exist.
        KeyError: If required columns are missing from the parquet.
    """
    # Validate input file
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    # Create output directories
    audio_dir = Path(output_dir) / audio_subdir
    text_dir = Path(output_dir) / text_subdir
    audio_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading parquet file: {parquet_path}")
    df = pd.read_parquet(parquet_path)

    # Validate columns
    required_columns = ['audio', 'text']
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    print(f"Found {len(df)} samples to extract")
    print(f"Audio output: {audio_dir}")
    print(f"Transcription output: {text_dir}")
    print("-" * 50)

    success_count = 0
    error_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting"):
        try:
            # Generate filename with zero-padded index
            base_filename = f"sample_{idx:05d}"

            # Extract audio bytes
            audio_data = row['audio']
            if isinstance(audio_data, dict) and 'bytes' in audio_data:
                audio_bytes = audio_data['bytes']
            elif isinstance(audio_data, bytes):
                audio_bytes = audio_data
            else:
                print(f"Warning: Unexpected audio format at index {idx}")
                error_count += 1
                continue

            # Save WAV file
            wav_path = audio_dir / f"{base_filename}.wav"
            with open(wav_path, 'wb') as f:
                f.write(audio_bytes)

            # Save transcription
            text_content = str(row['text']).strip()
            txt_path = text_dir / f"{base_filename}.txt"
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(text_content)

            success_count += 1

        except Exception as e:
            print(f"Error processing index {idx}: {e}")
            error_count += 1

    print("-" * 50)
    print(f"Extraction complete!")
    print(f"Successfully extracted: {success_count} samples")
    print(f"Errors: {error_count}")
    print(f"Audio files saved to: {audio_dir.absolute()}")
    print(f"Transcription files saved to: {text_dir.absolute()}")


if __name__ == "__main__":
    # Configuration
    PARQUET_FILE = "test.parquet"
    OUTPUT_DIR = "extracted_data"

    extract_parquet_data(
        parquet_path=PARQUET_FILE,
        output_dir=OUTPUT_DIR
    )
