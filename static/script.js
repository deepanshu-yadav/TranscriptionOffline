// DOM Elements
const uploadBox = document.getElementById('uploadBox');
const fileInput = document.getElementById('fileInput');
const transcribeBtn = document.getElementById('transcribeBtn');
const enableVAD = document.getElementById('enableVAD');
const enableNoiseRemoval = document.getElementById('enableNoiseRemoval');
const backend = document.getElementById('backend');

const uploadSection = document.getElementById('uploadSection');
const processingSection = document.getElementById('processingSection');
const resultsSection = document.getElementById('resultsSection');
const errorSection = document.getElementById('errorSection');

const processingStatus = document.getElementById('processingStatus');
const newTranscriptionBtn = document.getElementById('newTranscriptionBtn');
const retryBtn = document.getElementById('retryBtn');
const copyBtn = document.getElementById('copyBtn');

// New UI elements
const saveBtn = document.getElementById('saveBtn');
const downloadBtn = document.getElementById('downloadBtn');
const toggleSidebar = document.getElementById('toggleSidebar');
const transcriptList = document.getElementById('transcriptList');
const backToProcessingBtn = document.getElementById('backToProcessingBtn');

// Testing elements
const modeUploadBtn = document.getElementById('modeUploadBtn');
const modeTestingBtn = document.getElementById('modeTestingBtn');
const testingSection = document.getElementById('testingSection');
const testUploadBox = document.getElementById('testUploadBox');
const testFileInput = document.getElementById('testFileInput');
const selectedTestInfo = document.getElementById('selectedTestInfo');
const selectedTestFilename = document.getElementById('selectedTestFilename');
const testBandpass = document.getElementById('testBandpass');
const testNoiseReduce = document.getElementById('testNoiseReduce');
const testDeepFilter = document.getElementById('testDeepFilter');
const testVAD = document.getElementById('testVAD');
const runTestBtn = document.getElementById('runTestBtn');
const testResultsSection = document.getElementById('testResultsSection');
const testAudioPlayers = document.getElementById('testAudioPlayers');
const backToTestBtn = document.getElementById('backToTestBtn');

let selectedFile = null;
let selectedTestFile = null;
let lastTranscription = null;
// Track whether a transcription request is currently in progress (UI-wise)
let isProcessing = false;

// File selection handlers
uploadBox.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    handleFileSelect(e.target.files[0]);
});

// Drag and drop handlers
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('drag-over');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('drag-over');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('drag-over');
    handleFileSelect(e.dataTransfer.files[0]);
});

function handleFileSelect(file) {
    if (!file) return;

    const allowedTypes = ['audio/mpeg', 'audio/wav', 'audio/flac', 'audio/mp4', 'audio/ogg', 'audio/opus'];

    if (!allowedTypes.includes(file.type) && !file.name.match(/\.(mp3|wav|flac|m4a|ogg|opus)$/i)) {
        showError('Invalid file type. Please upload an audio file (MP3, WAV, FLAC, M4A, OGG, OPUS).');
        return;
    }

    selectedFile = file;
    uploadBox.querySelector('h2').textContent = `Selected: ${file.name}`;
    uploadBox.querySelector('p').textContent = `Size: ${formatFileSize(file.size)}`;
    transcribeBtn.disabled = false;
}

function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(2) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
}

// Transcription handler
transcribeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    // Mark processing state and show processing UI
    isProcessing = true;
    showProcessing();

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('backend', backend.value);
    formData.append('enable_vad', enableVAD.checked);
    formData.append('enable_noise_removal', enableNoiseRemoval.checked);

    try {
        const response = await fetch('/api/transcribe', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok && data.success) {
            isProcessing = false;
            // Hide the back-to-progress button when a run completes
            if (backToProcessingBtn) backToProcessingBtn.classList.add('hidden');
            showResults(data);
        } else {
            isProcessing = false;
            showError(data.error || 'Transcription failed');
        }
    } catch (error) {
        isProcessing = false;
        showError('Network error: ' + error.message);
    }
});

// UI State Management
function showProcessing() {
    uploadSection.classList.add('hidden');
    processingSection.classList.remove('hidden');
    resultsSection.classList.add('hidden');
    errorSection.classList.add('hidden');

    // Simulate processing status updates
    const statuses = [
        'Analyzing audio file...',
        'Detecting speech segments...',
        'Removing background noise...',
        'Processing with AI model...',
        'Generating transcription...',
        'Finalizing results...'
    ];

    let index = 0;
    const statusInterval = setInterval(() => {
        processingStatus.textContent = statuses[index];
        index = (index + 1) % statuses.length;
    }, 2000);

    // Store interval ID to clear it later
    window.statusInterval = statusInterval;
}

function updateTranscriptHeader(filename, created_at_ist) {
    const fn = document.getElementById('transcriptFilename');
    const sa = document.getElementById('transcriptSavedAt');
    if (fn) fn.textContent = filename || '-';
    if (sa) sa.textContent = created_at_ist ? formatToIST(created_at_ist) : '';
}

function showResults(data) {
    clearInterval(window.statusInterval);

    uploadSection.classList.add('hidden');
    processingSection.classList.add('hidden');
    resultsSection.classList.remove('hidden');
    errorSection.classList.add('hidden');

    // Populate stats
    document.getElementById('processingTime').textContent =
        `${data.processing_time.toFixed(2)}s`;

    document.getElementById('audioDuration').textContent =
        data.audio_duration ? `${data.audio_duration.toFixed(2)}s` : 'N/A';

    document.getElementById('chunksProcessed').textContent =
        (data.num_chunks && data.num_chunks > 1) ? data.num_chunks : '1 (No chunking)';

    document.getElementById('vadStatus').textContent =
        data.metadata.vad_enabled ? '✓ Yes' : '✗ No';

    // Render transcription text paragraph-wise using segments (grouped by chunk_id)
    const transcriptionEl = document.getElementById('transcriptionText');
    transcriptionEl.innerHTML = '';

    const segments = (data.segments || []).slice();

    if (segments.length > 0) {
        // Sort segments by start time
        segments.sort((a, b) => (a.start || 0) - (b.start || 0));

        // Group segments by chunk_id while preserving order
        const groups = [];
        for (const s of segments) {
            const chunk = s.chunk_id != null ? s.chunk_id : '0';
            const last = groups[groups.length - 1];
            if (!last || last.chunk_id !== chunk) {
                groups.push({ chunk_id: chunk, start: s.start || 0, end: s.end || 0, texts: [s.text || ''] });
            } else {
                last.texts.push(s.text || '');
                last.end = s.end || last.end;
            }
        }

        // Create paragraphs for each group. If gap between groups >= 3s, keep them separate (naturally paragraphs)
        for (let i = 0; i < groups.length; i++) {
            const g = groups[i];
            const paragraphText = g.texts.join(' ').trim();

            const p = document.createElement('div');
            p.className = 'transcript-paragraph';

            const meta = document.createElement('span');
            meta.className = 'para-meta';
            meta.textContent = `Chunk ${g.chunk_id} • ${formatTime(g.start)} - ${formatTime(g.end)}`;

            const content = document.createElement('div');
            content.className = 'para-content';
            content.textContent = paragraphText;

            p.appendChild(meta);
            p.appendChild(content);
            transcriptionEl.appendChild(p);
        }

        // Show segment details panel
        const segmentsSection = document.getElementById('segmentsSection');
        const segmentsList = document.getElementById('segmentsList');
        if (segmentsSection && segmentsList) {
            segmentsSection.classList.remove('hidden');
            segmentsList.innerHTML = '';
            groups.forEach((g, idx) => {
                const div = document.createElement('div');
                div.className = 'segment-item';
                const times = document.createElement('div');
                times.className = 'segment-times';
                times.textContent = `Chunk ${g.chunk_id} — ${formatTime(g.start)} to ${formatTime(g.end)}`;
                const textDiv = document.createElement('div');
                textDiv.textContent = g.texts.join(' ').trim();
                div.appendChild(times);
                div.appendChild(textDiv);
                segmentsList.appendChild(div);
            });
        }
    } else if (data.chunking_enabled && data.num_chunks && data.num_chunks > 1) {
        // Fallback: split raw text into num_chunks equal parts by words
        const words = (data.transcription || '').split(/\s+/).filter(Boolean);
        const per = Math.ceil(words.length / data.num_chunks);
        for (let i = 0; i < data.num_chunks; i++) {
            const slice = words.slice(i * per, (i + 1) * per).join(' ');
            const p = document.createElement('div');
            p.className = 'transcript-paragraph';
            const meta = document.createElement('span');
            meta.className = 'para-meta';
            meta.textContent = `Chunk ${i + 1}`;
            const content = document.createElement('div');
            content.className = 'para-content';
            content.textContent = slice.trim();
            p.appendChild(meta);
            p.appendChild(content);
            transcriptionEl.appendChild(p);
        }
        // hide detailed segments section
        const segmentsSection = document.getElementById('segmentsSection');
        if (segmentsSection) segmentsSection.classList.add('hidden');
    } else {
        // No segmentation info - show as single paragraph
        const p = document.createElement('div');
        p.className = 'transcript-paragraph';
        const content = document.createElement('div');
        content.className = 'para-content';
        content.textContent = data.transcription;
        p.appendChild(content);
        transcriptionEl.appendChild(p);
        const segmentsSection = document.getElementById('segmentsSection');
        if (segmentsSection) segmentsSection.classList.add('hidden');
    }

    // Metadata
    const metadata = {
        filename: data.filename,
        processing_time: `${data.processing_time.toFixed(2)}s`,
        chunking_enabled: data.chunking_enabled,
        num_chunks: data.num_chunks,
        backend: backend.value,
        ...data.metadata
    };

    document.getElementById('metadataContent').textContent =
        JSON.stringify(metadata, null, 2);

    // Update header (filename shown; not yet saved)
    updateTranscriptHeader(data.filename, null);

    // Store for save/download and enable actions
    lastTranscription = data;
    if (saveBtn) {
        saveBtn.disabled = false;
        saveBtn.classList.remove('saved');
        saveBtn.textContent = 'Save';
    }
    if (downloadBtn) {
        downloadBtn.disabled = false;
    }
}

function showError(message) {
    clearInterval(window.statusInterval);

    uploadSection.classList.add('hidden');
    processingSection.classList.add('hidden');
    resultsSection.classList.add('hidden');
    errorSection.classList.remove('hidden');

    document.getElementById('errorMessage').textContent = message;
}

function resetUI() {
    selectedFile = null;
    fileInput.value = '';
    uploadBox.querySelector('h2').textContent = 'Drag & Drop Audio File';
    uploadBox.querySelector('p').textContent = 'or click to browse';
    transcribeBtn.disabled = true;

    uploadSection.classList.remove('hidden');
    processingSection.classList.add('hidden');
    resultsSection.classList.add('hidden');
    errorSection.classList.add('hidden');

    // Clear header
    updateTranscriptHeader('', null);
}

// Button handlers
newTranscriptionBtn.addEventListener('click', resetUI);
retryBtn.addEventListener('click', resetUI);

// Mode Toggle Handlers
modeUploadBtn.addEventListener('click', () => {
    modeUploadBtn.classList.add('active');
    modeUploadBtn.classList.replace('btn-secondary', 'btn-primary');
    modeTestingBtn.classList.remove('active');
    modeTestingBtn.classList.replace('btn-primary', 'btn-secondary');

    uploadSection.classList.remove('hidden');
    testingSection.classList.add('hidden');
    testResultsSection.classList.add('hidden');
    resetUI();
});

modeTestingBtn.addEventListener('click', () => {
    modeTestingBtn.classList.add('active');
    modeTestingBtn.classList.replace('btn-secondary', 'btn-primary');
    modeUploadBtn.classList.remove('active');
    modeUploadBtn.classList.replace('btn-primary', 'btn-secondary');

    uploadSection.classList.add('hidden');
    testingSection.classList.remove('hidden');
    resultsSection.classList.add('hidden');
    errorSection.classList.add('hidden');
    testResultsSection.classList.add('hidden');

    // Reset test file selection
    selectedTestFile = null;
    selectedTestInfo.classList.add('hidden');
    runTestBtn.disabled = true;
});

// Test Dashboard - Native File Upload
testUploadBox.addEventListener('click', () => {
    testFileInput.click();
});

testFileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const allowedTypes = ['audio/mpeg', 'audio/wav', 'audio/flac', 'audio/mp4', 'audio/ogg', 'audio/opus'];
    if (!allowedTypes.includes(file.type) && !file.name.match(/\.(mp3|wav|flac|m4a|ogg|opus)$/i)) {
        showError('Invalid file type. Please upload an audio file (MP3, WAV, FLAC, M4A, OGG, OPUS).');
        return;
    }

    selectedTestFile = file;
    selectedTestFilename.textContent = `${file.name} (${formatFileSize(file.size)})`;
    selectedTestInfo.classList.remove('hidden');
    testUploadBox.querySelector('h2').textContent = `Selected: ${file.name}`;
    testUploadBox.querySelector('p').textContent = `Size: ${formatFileSize(file.size)}`;
    runTestBtn.disabled = false;
});

runTestBtn.addEventListener('click', async () => {
    if (!selectedTestFile) return;

    testingSection.classList.add('hidden');
    showProcessing();

    try {
        const formData = new FormData();
        formData.append('file', selectedTestFile);
        formData.append('apply_bandpass', testBandpass.checked);
        formData.append('apply_noise_reduce', testNoiseReduce.checked);
        formData.append('apply_deep_filter', testDeepFilter.checked);
        formData.append('apply_vad', testVAD.checked);

        const res = await fetch('/api/run_test', {
            method: 'POST',
            body: formData
        });

        const data = await res.json();

        if (data.success) {
            clearInterval(window.statusInterval);
            processingSection.classList.add('hidden');
            testResultsSection.classList.remove('hidden');

            // Show generated transcript (these elements are now inside testResultsSection)
            const genTranscriptOuter = document.getElementById('generatedTranscriptOuter');
            const genTranscriptText = document.getElementById('generatedTranscriptText');
            const trueBox = document.getElementById('trueTranscriptBox');
            const trueText = document.getElementById('trueTranscriptText');

            if (genTranscriptOuter && genTranscriptText) {
                genTranscriptOuter.classList.remove('hidden');
                genTranscriptText.textContent = data.transcription || "No transcription generated.";
            }

            renderTestPlayers(data.audio_urls);
        } else {
            showError(data.error || "Test pipeline failed");
        }
    } catch (e) {
        showError("Test execution failed: " + e.message);
    }
});

backToTestBtn.addEventListener('click', () => {
    testResultsSection.classList.add('hidden');
    testingSection.classList.remove('hidden');
    // Reset the upload box text
    testUploadBox.querySelector('h2').textContent = 'Select Audio for Testing';
    testUploadBox.querySelector('p').textContent = 'Click to browse and select an audio file';
});

function renderTestPlayers(urls) {
    testAudioPlayers.innerHTML = '';

    // Define the sequence to display
    const sequence = [
        { key: 'original', label: '1. Original Audio' },
        { key: 'bandpass', label: '2. Post-Bandpass Filter' },
        { key: 'spectral_nr', label: '3. Post-Spectral Noise Reduction' },
        { key: 'deepfilternet', label: '4. Post-DeepFilterNet' },
        { key: 'vad', label: '5. Post-VAD (Speech Only)' }
    ];

    sequence.forEach(step => {
        if (urls[step.key]) {
            const wrapper = document.createElement('div');
            wrapper.className = 'audio-player-wrapper';

            const title = document.createElement('h4');
            title.textContent = step.label;

            const audio = document.createElement('audio');
            audio.controls = true;
            // Add timestamp query parameter to bypass browser caching for repeated runs
            audio.src = urls[step.key] + '?t=' + new Date().getTime();

            wrapper.appendChild(title);
            wrapper.appendChild(audio);
            testAudioPlayers.appendChild(wrapper);
        }
    });
}

// Back to processing button behavior
if (backToProcessingBtn) {
    backToProcessingBtn.addEventListener('click', () => {
        // Show processing view again; do not clear isProcessing flag as processing may still be active
        uploadSection.classList.add('hidden');
        processingSection.classList.remove('hidden');
        resultsSection.classList.add('hidden');
        errorSection.classList.add('hidden');
        backToProcessingBtn.classList.add('hidden');

        // If the statusInterval is not running but we are marked as processing, re-run showProcessing to restart status messages
        if (isProcessing && !window.statusInterval) {
            showProcessing();
        }
    });
}

copyBtn.addEventListener('click', () => {
    // Copy expanded paragraph text rather than raw innerText fragment
    const paragraphs = Array.from(document.querySelectorAll('.transcript-paragraph .para-content'));
    const text = paragraphs.map(p => p.textContent.trim()).filter(Boolean).join('\n\n');
    navigator.clipboard.writeText(text).then(() => {
        copyBtn.textContent = '✓ Copied!';
        setTimeout(() => {
            copyBtn.textContent = 'Copy';
        }, 2000);
    });
});

// Toast helper
function showToast(message, type = 'success', duration = 3500) {
    const container = document.getElementById('toastContainer');
    if (!container) return;
    const el = document.createElement('div');
    el.className = `toast ${type === 'error' ? 'toast-error' : 'toast-success'}`;
    el.textContent = message;
    container.appendChild(el);

    // Auto-remove after duration with fade out
    setTimeout(() => {
        el.style.animation = 'toast-out 200ms ease-in forwards';
        setTimeout(() => el.remove(), 220);
    }, duration);
}

// Async sweet confirmation modal (resolves true/false)
function showConfirm(message, title = 'Confirm', okLabel = 'Yes, Open') {
    return new Promise((resolve) => {
        const modal = document.getElementById('confirmModal');
        const msg = document.getElementById('confirmMessage');
        const t = document.getElementById('confirmTitle');
        const ok = document.getElementById('confirmOk');
        const cancel = document.getElementById('confirmCancel');
        const overlay = document.getElementById('modalOverlay');

        if (!modal || !msg || !ok || !cancel) {
            // fallback to native confirm
            resolve(window.confirm(message));
            return;
        }

        t.textContent = title;
        msg.textContent = message;
        // set custom label for confirm
        const previousOkText = ok.textContent;
        ok.textContent = okLabel;

        modal.classList.remove('hidden');
        modal.setAttribute('aria-hidden', 'false');

        // Focus management
        const previousActive = document.activeElement;
        ok.focus();

        const cleanup = () => {
            modal.classList.add('hidden');
            modal.setAttribute('aria-hidden', 'true');
            // restore ok label
            ok.textContent = previousOkText;
            ok.removeEventListener('click', onOk);
            cancel.removeEventListener('click', onCancel);
            overlay.removeEventListener('click', onCancel);
            document.removeEventListener('keydown', onKey);
            if (previousActive) previousActive.focus();
        };

        const onOk = () => { cleanup(); resolve(true); };
        const onCancel = () => { cleanup(); resolve(false); };
        const onKey = (e) => { if (e.key === 'Escape') onCancel(); };

        ok.addEventListener('click', onOk);
        cancel.addEventListener('click', onCancel);
        overlay.addEventListener('click', onCancel);
        document.addEventListener('keydown', onKey);
    });
}

// Format ISO date or Date to Indian Standard Time string 'YYYY-MM-DD HH:MM:SS (IST)'
function formatToIST(isoOrDate) {
    const d = new Date(isoOrDate);
    if (isNaN(d.getTime())) return isoOrDate || '';
    const parts = new Intl.DateTimeFormat('en', {
        year: 'numeric', month: '2-digit', day: '2-digit',
        hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
        timeZone: 'Asia/Kolkata'
    }).formatToParts(d);
    const map = {};
    for (const p of parts) map[p.type] = p.value;
    return `${map.year}-${map.month}-${map.day} ${map.hour}:${map.minute}:${map.second} (IST)`;
}

// Format seconds to mm:ss or hh:mm:ss
function formatTime(sec) {
    if (sec == null || isNaN(sec)) return '0:00';
    sec = Math.floor(sec);
    const s = sec % 60;
    const m = Math.floor((sec % 3600) / 60);
    const h = Math.floor(sec / 3600);
    if (h > 0) {
        return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    }
    return `${m}:${String(s).padStart(2, '0')}`;
}


// Save transcription to DB
if (saveBtn) {
    saveBtn.addEventListener('click', async () => {
        if (!lastTranscription) return;
        saveBtn.disabled = true;
        try {
            // Check for existing filename first
            const listRes = await fetch('/api/transcriptions');
            let shouldProceed = true;
            if (listRes.ok) {
                const list = await listRes.json();
                const existing = list.find(i => i.filename.toLowerCase() === lastTranscription.filename.toLowerCase());
                if (existing) {
                    const savedAt = existing.created_at_ist ? formatToIST(existing.created_at_ist) : formatToIST(existing.created_at);
                    const confirmMsg = `A transcription for "${lastTranscription.filename}" already exists (saved on ${savedAt}).\n\nDo you want to save another copy?`;
                    const ok = await showConfirm(confirmMsg, 'Duplicate transcript detected', 'Save Anyway');
                    if (!ok) {
                        showToast('Save cancelled', 'error');
                        saveBtn.disabled = false;
                        return;
                    }
                }
            }

            // Prepare metadata with all processing metrics
            const metaToSave = {
                ...(lastTranscription.metadata || {}),
                processing_time: lastTranscription.processing_time,
                audio_duration: lastTranscription.audio_duration,
                chunking_enabled: lastTranscription.chunking_enabled,
                num_chunks: lastTranscription.num_chunks,
                vad_enabled: lastTranscription.metadata ? lastTranscription.metadata.vad_enabled : false
            };

            const payload = {
                filename: lastTranscription.filename,
                transcription: lastTranscription.transcription,
                backend: backend.value,
                metadata: metaToSave
            };

            const res = await fetch('/api/transcriptions', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const result = await res.json();
            if (res.ok && result.success) {
                saveBtn.classList.add('saved');
                saveBtn.textContent = 'Saved ✓';
                if (lastTranscription) {
                    lastTranscription.id = result.id;
                    // store IST returned by server and update header
                    if (result.created_at_ist) {
                        lastTranscription.created_at_ist = result.created_at_ist;
                        updateTranscriptHeader(lastTranscription.filename, result.created_at_ist);
                    }
                }
                loadSavedTranscripts();
                showToast('Transcription saved', 'success');
            } else {
                showError(result.error || 'Failed to save transcription');
                showToast('Failed to save transcription', 'error');
                saveBtn.disabled = false;
            }
        } catch (err) {
            showError('Network error: ' + err.message);
            saveBtn.disabled = false;
        }
    });
}

// Download transcription as a .txt file (use IST timestamp)
if (downloadBtn) {
    downloadBtn.addEventListener('click', () => {
        if (!lastTranscription) return;
        // If the saved transcription already includes 'Transcribed at', don't append again
        const alreadyHas = /Transcribed at/i.test(lastTranscription.transcription);

        // Build IST timestamp in YYYY-MM-DD HH:MM:SS format
        const now = new Date();
        const parts = new Intl.DateTimeFormat('en', {
            year: 'numeric', month: '2-digit', day: '2-digit',
            hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
            timeZone: 'Asia/Kolkata'
        }).formatToParts(now);
        const map = {};
        for (const p of parts) map[p.type] = p.value;
        const ts = `${map.year}-${map.month}-${map.day} ${map.hour}:${map.minute}:${map.second} (IST)`;

        const content = alreadyHas ? lastTranscription.transcription : (lastTranscription.transcription + "\n\nTranscribed at " + ts);
        const blob = new Blob([content], { type: 'text/plain' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        const baseName = lastTranscription.filename || 'transcription';
        a.download = baseName.replace(/\.[^/.]+$/, '') + '.txt';
        document.body.appendChild(a);
        a.click();
        a.remove();
    });
}

// Sidebar toggle (set initial aria state and update on click)
if (toggleSidebar) {
    const sidebarEl = document.getElementById('sidebar');
    // Initialize aria-expanded from current state
    toggleSidebar.setAttribute('aria-expanded', sidebarEl.classList.contains('collapsed') ? 'false' : 'true');

    toggleSidebar.addEventListener('click', () => {
        sidebarEl.classList.toggle('collapsed');
        const expanded = !sidebarEl.classList.contains('collapsed');
        toggleSidebar.setAttribute('aria-expanded', expanded ? 'true' : 'false');
        // Remove pulse hint after first manual open
        toggleSidebar.style.animation = 'none';
    });
}

// Load saved transcripts and render in sidebar
async function loadSavedTranscripts() {
    if (!transcriptList) return;
    try {
        const res = await fetch('/api/transcriptions');
        const list = await res.json();
        transcriptList.innerHTML = '';
        list.forEach(item => {
            const div = document.createElement('div');
            div.className = 'transcript-item';
            div.dataset.id = item.id;

            // Title/content - prefer IST timestamp if available
            const title = document.createElement('div');
            title.className = 'transcript-title';
            const createdDisplay = item.created_at_ist ? formatToIST(item.created_at_ist) : formatToIST(item.created_at);
            title.textContent = `${item.filename} — ${createdDisplay}`;
            title.addEventListener('click', () => fetchTranscriptById(item.id));

            // Delete button
            const del = document.createElement('button');
            del.className = 'transcript-delete';
            del.title = 'Delete this transcript';
            del.setAttribute('aria-label', `Delete ${item.filename}`);
            del.textContent = '✕';
            del.addEventListener('click', async (e) => {
                e.stopPropagation();
                const ok = await showConfirm(`Delete transcript "${item.filename}"? This action cannot be undone.`, 'Delete transcript', 'Delete');
                if (!ok) return;
                try {
                    const res = await fetch(`/api/transcriptions/${item.id}`, { method: 'DELETE' });
                    const j = await res.json();
                    if (res.ok && j.success) {
                        // If the deleted transcript is currently displayed, reset UI
                        if (lastTranscription && lastTranscription.id === item.id) {
                            resetUI();
                        }
                        await loadSavedTranscripts();
                        showToast('Transcription deleted', 'success');
                    } else {
                        showError(j.error || 'Failed to delete transcript');
                        showToast('Failed to delete transcript', 'error');
                    }
                } catch (err) {
                    showError('Network error: ' + err.message);
                }
            });

            div.appendChild(title);
            div.appendChild(del);
            transcriptList.appendChild(div);
        });

        // If there are saved transcripts, ensure toggle shows hint until user interacts
        const sidebar = document.getElementById('sidebar');
        if (list.length > 0 && sidebar.classList.contains('collapsed')) {
            // keep pulse animation (handled by CSS) until clicked
        }
    } catch (err) {
        console.warn('Could not load saved transcripts', err);
    }
}

// Fetch one saved transcription by id and show it
async function fetchTranscriptById(id) {
    try {
        // If a transcription is in progress, ask before hiding it
        if (isProcessing && !confirm('A transcription is currently in progress.\n\nDo you want to stop viewing progress and open the saved transcript? You can return to progress using the Back to Progress button.')) {
            return;
        }

        const res = await fetch(`/api/transcriptions/${id}`);
        if (!res.ok) return;
        const data = await res.json();
        // Show in results area
        document.getElementById('transcriptionText').textContent = data.transcription;

        // Populate stats from metadata if available
        const meta = data.metadata || {};

        // Processing Time
        if (meta.processing_time !== undefined) {
            document.getElementById('processingTime').textContent = `${Number(meta.processing_time).toFixed(2)}s`;
        } else {
            document.getElementById('processingTime').textContent = '-';
        }

        // Audio Duration
        if (meta.audio_duration !== undefined) {
            document.getElementById('audioDuration').textContent = `${Number(meta.audio_duration).toFixed(2)}s`;
        } else {
            document.getElementById('audioDuration').textContent = '-';
        }

        // Chunks Processed
        if (meta.num_chunks && meta.num_chunks > 1) {
            document.getElementById('chunksProcessed').textContent = meta.num_chunks;
        } else {
            document.getElementById('chunksProcessed').textContent = '1 (No chunking)';
        }

        // VAD Status
        if (meta.vad_enabled !== undefined) {
            document.getElementById('vadStatus').textContent = meta.vad_enabled ? '✓ Yes' : '✗ No';
        } else {
            document.getElementById('vadStatus').textContent = '-';
        }

        const metaObj = {
            filename: data.filename,
            created_at: data.created_at,
            created_at_ist: data.created_at_ist || (data.metadata && data.metadata.transcribed_at_ist),
            metadata: data.metadata
        };
        document.getElementById('metadataContent').textContent = JSON.stringify(metaObj, null, 2);

        uploadSection.classList.add('hidden');
        processingSection.classList.add('hidden');
        resultsSection.classList.remove('hidden');
        errorSection.classList.add('hidden');

        // Update lastTranscription so user can download the saved text
        lastTranscription = { id: data.id, filename: data.filename, transcription: data.transcription, metadata: data.metadata };
        if (saveBtn) { saveBtn.disabled = true; saveBtn.classList.add('saved'); saveBtn.textContent = 'Saved ✓'; }
        if (downloadBtn) downloadBtn.disabled = false;

        // Update header with saved IST if available
        const ist = data.created_at_ist || (data.metadata && data.metadata.transcribed_at_ist);
        updateTranscriptHeader(data.filename, ist);

        // If there is an ongoing transcription, show the Back to Progress button
        if (isProcessing && backToProcessingBtn) {
            backToProcessingBtn.classList.remove('hidden');
        } else if (backToProcessingBtn) {
            backToProcessingBtn.classList.add('hidden');
        }
    } catch (err) {
        showError('Could not fetch transcript: ' + err.message);
    }
}

// Load saved transcripts on startup
loadSavedTranscripts();