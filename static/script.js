document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const browseBtn = document.getElementById('browse-btn');
    const previewArea = document.getElementById('preview-area');
    const imagePreview = document.getElementById('image-preview');
    const cancelBtn = document.getElementById('cancel-btn');
    const analyzeBtn = document.getElementById('analyze-btn');

    const resultSection = document.getElementById('result-section');
    const loader = document.getElementById('loader');
    const resultContent = document.getElementById('result-content');
    const resultOriginal = document.getElementById('result-original');
    const resultHeatmap = document.getElementById('result-heatmap');
    const resultBbox = document.getElementById('result-bbox');
    const predictedLabel = document.getElementById('predicted-label');
    const confidenceScore = document.getElementById('confidence-score');
    const confidenceFill = document.getElementById('confidence-fill');
    const newScanBtn = document.getElementById('new-scan-btn');
    const downloadPdfBtn = document.getElementById('download-pdf-btn');

    let currentFile = null;

    // File Drop Zone Listeners
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    dropZone.addEventListener('drop', handleDrop, false);
    
    browseBtn.addEventListener('click', (e) => {
        e.preventDefault();
        fileInput.click();
    });

    fileInput.addEventListener('change', function() {
        if (this.files && this.files[0]) {
            handleFile(this.files[0]);
        }
    });

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const file = dt.files[0];
        handleFile(file);
    }

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please upload an image file (JPG/PNG).');
            return;
        }

        currentFile = file;
        const reader = new FileReader();

        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropZone.classList.add('hidden');
            previewArea.classList.remove('hidden');
        };

        reader.readAsDataURL(file);
    }

    // Cancel Button
    cancelBtn.addEventListener('click', () => {
        currentFile = null;
        fileInput.value = '';
        previewArea.classList.add('hidden');
        dropZone.classList.remove('hidden');
    });

    // Analyze Button
    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        document.getElementById('upload-section').style.display = 'none'; 
        
        resultSection.classList.remove('hidden');
        loader.classList.remove('hidden');
        resultContent.classList.add('hidden');

        const formData = new FormData();
        formData.append('file', currentFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok) {
                // Update UI with results
                resultOriginal.src = data.original_image;
                resultHeatmap.src = data.heatmap_image + "?t=" + new Date().getTime(); 
                if(data.bbox_image) {
                    resultBbox.src = data.bbox_image + "?t=" + new Date().getTime();
                    document.getElementById('bbox-container').classList.remove('hidden');
                }
                
                predictedLabel.innerText = data.label;
                
                // Set color based on label (Normal = green, others = red/orange)
                if(data.label.toLowerCase() === 'normal') {
                    predictedLabel.style.color = 'var(--accent-color)';
                    confidenceFill.style.background = 'linear-gradient(90deg, #10b981, #34d399)';
                } else {
                    predictedLabel.style.color = 'var(--danger-color)';
                    confidenceFill.style.background = 'var(--danger-bg)';
                }

                confidenceScore.innerText = data.confidence;
                
                // Animate progress bar
                setTimeout(() => {
                    confidenceFill.style.width = data.confidence;
                }, 100);

                loader.classList.add('hidden');
                resultContent.classList.remove('hidden');
            } else {
                alert('Analysis Rejected: ' + (data.message || data.error || 'Unknown error'));
                resetUI();
            }
        } catch (error) {
            console.error('Error:', error);
            alert('A network error occurred. Ensure the server is running.');
            resetUI();
        }
    });

    // Generate PDF Report
    if (downloadPdfBtn) {
        downloadPdfBtn.addEventListener('click', () => {
            const element = document.getElementById('report-container');
            const opt = {
                margin:       0.5,
                filename:     'Medical_XRay_Report.pdf',
                image:        { type: 'jpeg', quality: 0.98 },
                html2canvas:  { scale: 2, useCORS: true },
                jsPDF:        { unit: 'in', format: 'letter', orientation: 'portrait' }
            };
            
            // Add a small loading class to button
            downloadPdfBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Generating PDF...';
            
            html2pdf().set(opt).from(element).save().then(() => {
                downloadPdfBtn.innerHTML = '<i class="fa-solid fa-file-pdf"></i> Download PDF Report';
            });
        });
    }

    // New Scan Button
    newScanBtn.addEventListener('click', resetUI);

    function resetUI() {
        currentFile = null;
        fileInput.value = '';
        document.getElementById('upload-section').style.display = 'block';
        previewArea.classList.add('hidden');
        dropZone.classList.remove('hidden');
        resultSection.classList.add('hidden');
        confidenceFill.style.width = '0%';
    }
});
