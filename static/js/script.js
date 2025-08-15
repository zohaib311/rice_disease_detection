
document.addEventListener('DOMContentLoaded', function () {
    const dropArea = document.getElementById('drop-area');
    const fileInput = document.getElementById('fileElem');
    const preview = document.getElementById('preview');

    // Drag & drop
    dropArea.addEventListener('dragover', function (e) {
        e.preventDefault();
        dropArea.style.background = '#e3f0ff';
    });
    dropArea.addEventListener('dragleave', function (e) {
        e.preventDefault();
        dropArea.style.background = '#f8fbff';
    });
    dropArea.addEventListener('drop', function (e) {
        e.preventDefault();
        dropArea.style.background = '#f8fbff';
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            showPreview(fileInput.files[0]);
        }
    });

    // Manual select
    fileInput.addEventListener('change', function () {
        if (fileInput.files.length) {
            showPreview(fileInput.files[0]);
        }
    });

    function showPreview(file) {
        preview.innerHTML = '';
        if (file && file.type.startsWith('image/')) {
            const reader = new FileReader();
            reader.onload = function (e) {
                preview.innerHTML = `
                    <img src="${e.target.result}" alt="Preview" style="max-width:140px;max-height:150px;border-radius:6px;box-shadow:0 2px 8px rgba(40,167,69,0.15);margin-bottom:4px;">
                    <div style="font-size:0.8rem;color:#333;">${file.name}</div>
                `;
            };
            reader.readAsDataURL(file);
        }
    }
});


// Spinner script 

document.querySelectorAll('form').forEach(form => {
    form.addEventListener('submit', function () {
        document.getElementById('loading-spinner').style.display = 'flex';
    });
});