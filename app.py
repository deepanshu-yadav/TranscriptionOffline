"""
Flask API for Audio Transcription
Provides REST API endpoints for uploading and transcribing audio files
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import os
import time
from pathlib import Path
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo
from flask_sqlalchemy import SQLAlchemy
import sqlalchemy.exc

# Import the transcription function
from run_transcription import transcribe_audio

# Suppress ONNX warnings
warnings.filterwarnings('ignore', category=UserWarning, module='onnxruntime')

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'output'
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'm4a', 'ogg', 'opus'}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('templates', exist_ok=True)

# === Database (PostgreSQL only) ===
# Prefer DATABASE_URL env var (e.g. postgresql://user:pass@host:port/Testing)
# Fallback builds a URI from individual PG_* env vars and uses database name 'Testing'
pg_url = os.environ.get('DATABASE_URL')
if not pg_url:
    pg_user = os.environ.get('PG_USER', 'postgres')
    pg_password = os.environ.get('PG_PASSWORD', 'admin')
    pg_host = os.environ.get('PG_HOST', 'localhost')
    pg_port = os.environ.get('PG_PORT', '5432')
    pg_db = os.environ.get('PG_DB', 'Testing')
    # Build a SQLAlchemy-compatible PostgreSQL URL
    pg_password_part = f":{pg_password}" if pg_password else ''
    pg_url = f"postgresql://{pg_user}{pg_password_part}@{pg_host}:{pg_port}/{pg_db}"

app.config['SQLALCHEMY_DATABASE_URI'] = pg_url
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize DB
db = SQLAlchemy(app)

# Model for transcripts (explicit table name 'transcripts')
class Transcript(db.Model):
    __tablename__ = 'transcripts'
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(256), nullable=False)
    transcription = db.Column(db.Text, nullable=False)
    backend = db.Column(db.String(64))
    # Use attribute name 'meta' to avoid reserved Declarative attribute 'metadata'
    # Keep the actual DB column name as 'metadata' for API compatibility
    meta = db.Column('metadata', db.JSON, nullable=True)
    # Use local server time for created_at so 'Transcribed at' matches local expectation
    created_at = db.Column(db.DateTime, default=datetime.now)

# Create tables (attempt to create the 'transcripts' table in DB)
try:
    with app.app_context():
        db.create_all()
        print(f"Connected to DB and ensured table 'transcripts' exists: {pg_url}")
except sqlalchemy.exc.SQLAlchemyError as e:
    print(f"ERROR: Could not initialize database: {e}")
    # Re-raise so the server operator notices the DB is not available
    raise



def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Serve the main HTML page."""
    return render_template('index.html')


@app.route('/api/transcribe', methods=['POST'])
def transcribe():
    """
    API endpoint for transcribing audio files.
    
    Expects:
        - file: Audio file (multipart/form-data)
        - backend: (optional) 'parakeet' or 'whisper', default: 'parakeet'
        - enable_vad: (optional) boolean, default: true
        - enable_noise_removal: (optional) boolean, default: true
        
    Returns:
        JSON with transcription results or error message
    """
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check if file type is allowed
        if not allowed_file(file.filename):
            return jsonify({
                'error': f'File type not allowed. Supported formats: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = int(time.time())
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        # Get optional parameters
        backend = request.form.get('backend', 'parakeet')
        enable_vad = request.form.get('enable_vad', 'true').lower() == 'true'
        enable_noise_removal = request.form.get('enable_noise_removal', 'true').lower() == 'true'
        
        print(f"\n{'='*60}")
        print(f"Processing file: {filename}")
        print(f"Backend: {backend}")
        print(f"VAD: {enable_vad}, Noise Removal: {enable_noise_removal}")
        print(f"{'='*60}\n")
        
        # Run transcription
        result = transcribe_audio(
            audio_file=filepath,
            backend=backend,
            enable_vad=enable_vad,
            enable_noise_removal=enable_noise_removal,
            output_dir=app.config['OUTPUT_FOLDER']
        )
        
        # Clean up uploaded file
        try:
            os.remove(filepath)
        except:
            pass
        
        # Return results
        return jsonify({
            'success': True,
            'filename': filename,
            'transcription': result['text'],
            'processing_time': result['processing_time_seconds'],
            'audio_duration': result.get('speech_duration_seconds'),
            'chunking_enabled': result.get('chunking_enabled', False),
            'num_chunks': result.get('num_chunks', 1),
            'segments': result.get('segments', []),
            'metadata': {
                'vad_enabled': result['vad_enabled'],
                'noise_removal_enabled': result['noise_removal_enabled'],
                'chunk_duration': result.get('chunk_duration'),
                'overlap_duration': result.get('overlap_duration'),
                'num_workers': result.get('num_workers'),
                'language': result.get('language', 'en')
            }
        })
    
    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 404
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error during transcription:\n{error_details}")
        return jsonify({
            'error': f'Transcription failed: {str(e)}',
            'details': error_details
        }), 500


@app.route('/api/transcriptions', methods=['GET'])
def list_transcriptions():
    """List saved transcriptions ordered by newest first."""
    records = Transcript.query.order_by(Transcript.created_at.desc()).all()
    return jsonify([{
        'id': r.id,
        'filename': r.filename,
        'created_at': r.created_at.isoformat(),
        'created_at_ist': (r.meta.get('transcribed_at_ist') if r.meta else None)
    } for r in records])


@app.route('/api/transcriptions', methods=['POST'])
def save_transcription():
    """Save a transcription to the 'transcripts' table. Expects JSON with 'filename' and 'transcription'."""
    data = request.get_json()
    if not data or 'filename' not in data or 'transcription' not in data:
        return jsonify({'error': 'filename and transcription are required'}), 400

    filename = data['filename']
    transcription = data['transcription']
    backend_val = data.get('backend')
    metadata = data.get('metadata')

    # Record creation time in UTC
    created_at = datetime.utcnow()

    # Compute Indian Standard Time (Asia/Kolkata)
    ist = datetime.now(ZoneInfo('Asia/Kolkata'))
    transcribed_line = f"\n\nTranscribed at {ist.strftime('%Y-%m-%d %H:%M:%S')} (IST)"
    full_transcription = transcription + transcribed_line

    # Ensure metadata is a dict and store IST timestamp inside it
    metadata = metadata or {}
    metadata['transcribed_at_ist'] = ist.isoformat()

    record = Transcript(
        filename=filename,
        transcription=full_transcription,
        backend=backend_val,
        meta=metadata,
        created_at=created_at
    )
    db.session.add(record)
    db.session.commit()

    return jsonify({'success': True, 'id': record.id, 'created_at': created_at.isoformat(), 'created_at_ist': ist.isoformat()}), 201


@app.route('/api/transcriptions/<int:tid>', methods=['GET'])
def get_transcription(tid):
    """Retrieve a saved transcription by id."""
    record = Transcript.query.get_or_404(tid)
    return jsonify({
        'id': record.id,
        'filename': record.filename,
        'transcription': record.transcription,
        'created_at': record.created_at.isoformat(),
        'created_at_ist': (record.meta.get('transcribed_at_ist') if record.meta else None),
        'metadata': record.meta
    })


@app.route('/api/transcriptions/<int:tid>', methods=['DELETE'])
def delete_transcription(tid):
    """Delete a saved transcription by id."""
    record = Transcript.query.get_or_404(tid)
    try:
        db.session.delete(record)
        db.session.commit()
        return jsonify({'success': True, 'id': tid}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to delete transcription', 'details': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'service': 'Audio Transcription API',
        'version': '1.0.0'
    })


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🎙️  Audio Transcription API Server")
    print("="*60)
    print(f"Upload folder: {os.path.abspath(UPLOAD_FOLDER)}")
    print(f"Output folder: {os.path.abspath(OUTPUT_FOLDER)}")
    print(f"Allowed formats: {', '.join(ALLOWED_EXTENSIONS)}")
    print(f"Max file size: {MAX_FILE_SIZE // (1024*1024)}MB")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=6400)
