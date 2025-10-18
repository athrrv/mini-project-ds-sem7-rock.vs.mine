// JavaScript for SONAR Classification Web App

let currentModel = null;

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    loadDatasetInfo();
    setupEventListeners();
});

// Setup event listeners
function setupEventListeners() {
    // Algorithm selection buttons
    document.querySelectorAll('.algorithm-btn').forEach(btn => {
        btn.addEventListener('click', function() {
            const algorithm = this.dataset.algorithm;
            trainAlgorithm(algorithm);
        });
    });

    // Compare all algorithms button
    document.getElementById('compareAllBtn').addEventListener('click', compareAllAlgorithms);

    // Prediction buttons
    document.getElementById('predictBtn').addEventListener('click', predictSingle);
    document.getElementById('predictBatchBtn').addEventListener('click', predictBatch);
}

// Load dataset information
async function loadDatasetInfo() {
    try {
        const response = await fetch('/dataset_info');
        const data = await response.json();
        
        const datasetInfoDiv = document.getElementById('datasetInfo');
        datasetInfoDiv.innerHTML = `
            <div class="row">
                <div class="col-md-3">
                    <div class="dataset-stat">
                        <div class="dataset-stat-value">${data.train_samples}</div>
                        <div class="dataset-stat-label">Training Samples</div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="dataset-stat">
                        <div class="dataset-stat-value">${data.test_samples}</div>
                        <div class="dataset-stat-label">Test Samples</div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="dataset-stat">
                        <div class="dataset-stat-value">${data.features}</div>
                        <div class="dataset-stat-label">Features</div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="dataset-stat">
                        <div class="dataset-stat-value">${data.classes.length}</div>
                        <div class="dataset-stat-label">Classes</div>
                    </div>
                </div>
            </div>
            <div class="row mt-3">
                <div class="col-12">
                    <div class="alert alert-info">
                        <strong>Classes:</strong> ${data.classes.join(', ')}
                    </div>
                </div>
            </div>
        `;
    } catch (error) {
        console.error('Error loading dataset info:', error);
        document.getElementById('datasetInfo').innerHTML = 
            '<div class="alert alert-danger">Error loading dataset information</div>';
    }
}

// Train algorithm
async function trainAlgorithm(algorithm) {
    showLoadingModal();
    
    try {
        // Update button state
        document.querySelectorAll('.algorithm-btn').forEach(btn => btn.classList.remove('active'));
        document.querySelector(`[data-algorithm="${algorithm}"]`).classList.add('active');
        
        const response = await fetch('/train', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ algorithm: algorithm })
        });
        
        const data = await response.json();
        
        if (data.success) {
            currentModel = data.result.model_name;
            updateCurrentModelInfo(data.result);
            displayResults(data.result);
        } else {
            showError('Error training model: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        showError('Network error occurred');
    } finally {
        hideLoadingModal();
    }
}

// Update current model info in sidebar
function updateCurrentModelInfo(result) {
    const currentModelSection = document.getElementById('currentModelSection');
    const currentModelInfo = document.getElementById('currentModelInfo');
    
    currentModelInfo.innerHTML = `
        <div class="model-info">
            <h6 class="text-primary mb-2">${result.model_name}</h6>
            <div class="model-metrics">
                <div class="metric-item">
                    <small class="text-muted">Accuracy:</small>
                    <strong class="text-success">${(result.accuracy * 100).toFixed(2)}%</strong>
                </div>
                <div class="metric-item">
                    <small class="text-muted">Precision:</small>
                    <strong>${result.precision.toFixed(3)}</strong>
                </div>
                <div class="metric-item">
                    <small class="text-muted">Recall:</small>
                    <strong>${result.recall.toFixed(3)}</strong>
                </div>
                <div class="metric-item">
                    <small class="text-muted">F1-Score:</small>
                    <strong>${result.f1.toFixed(3)}</strong>
                </div>
            </div>
        </div>
    `;
    
    currentModelSection.style.display = 'block';
}

// Compare all algorithms
async function compareAllAlgorithms() {
    showLoadingModal();
    
    try {
        const response = await fetch('/compare', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            }
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayComparisonResults(data.results);
        } else {
            showError('Error comparing algorithms: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        showError('Network error occurred');
    } finally {
        hideLoadingModal();
    }
}

// Display results for single algorithm
function displayResults(result) {
    const resultsSection = document.getElementById('resultsSection');
    const resultsContent = document.getElementById('resultsContent');
    
    resultsContent.innerHTML = `
        <div class="fade-in">
            <h4 class="mb-4">
                <i class="fas fa-chart-line me-2"></i>
                ${result.model_name} Results
            </h4>
            
            <!-- Metrics -->
            <div class="row mb-4">
                <div class="col-md-3">
                    <div class="metric-card">
                        <div class="metric-value">${(result.accuracy * 100).toFixed(2)}%</div>
                        <div class="metric-label">Accuracy</div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="metric-card">
                        <div class="metric-value">${result.precision.toFixed(4)}</div>
                        <div class="metric-label">Precision</div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="metric-card">
                        <div class="metric-value">${result.recall.toFixed(4)}</div>
                        <div class="metric-label">Recall</div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="metric-card">
                        <div class="metric-value">${result.f1.toFixed(4)}</div>
                        <div class="metric-label">F1-Score</div>
                    </div>
                </div>
            </div>
            
            <!-- Confusion Matrix and Confidence Distribution -->
            <div class="row mb-4">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header bg-info text-white">
                            <h5 class="mb-0">
                                <i class="fas fa-th me-2"></i>
                                Confusion Matrix
                            </h5>
                        </div>
                        <div class="card-body text-center">
                            <img src="data:image/png;base64,${result.confusion_matrix_plot}" 
                                 class="img-fluid" alt="Confusion Matrix">
                        </div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header bg-info text-white">
                            <h5 class="mb-0">
                                <i class="fas fa-chart-bar me-2"></i>
                                Confidence Distribution
                            </h5>
                        </div>
                        <div class="card-body text-center">
                            ${result.confidence_plot ? 
                                `<img src="data:image/png;base64,${result.confidence_plot}" 
                                      class="img-fluid" alt="Confidence Distribution">` :
                                '<p class="text-muted">Confidence plot not available for this model</p>'
                            }
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Classification Report -->
            <div class="row">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header bg-secondary text-white">
                            <h5 class="mb-0">
                                <i class="fas fa-table me-2"></i>
                                Detailed Classification Report
                            </h5>
                        </div>
                        <div class="card-body">
                            <div class="table-responsive">
                                <table class="table table-striped">
                                    <thead>
                                        <tr>
                                            <th>Class</th>
                                            <th>Precision</th>
                                            <th>Recall</th>
                                            <th>F1-Score</th>
                                            <th>Support</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        <tr>
                                            <td>Rock</td>
                                            <td>${result.classification_report.Rock.precision.toFixed(4)}</td>
                                            <td>${result.classification_report.Rock.recall.toFixed(4)}</td>
                                            <td>${result.classification_report.Rock['f1-score'].toFixed(4)}</td>
                                            <td>${result.classification_report.Rock.support}</td>
                                        </tr>
                                        <tr>
                                            <td>Mine</td>
                                            <td>${result.classification_report.Mine.precision.toFixed(4)}</td>
                                            <td>${result.classification_report.Mine.recall.toFixed(4)}</td>
                                            <td>${result.classification_report.Mine['f1-score'].toFixed(4)}</td>
                                            <td>${result.classification_report.Mine.support}</td>
                                        </tr>
                                        <tr class="table-info">
                                            <td><strong>Weighted Avg</strong></td>
                                            <td><strong>${result.classification_report['weighted avg'].precision.toFixed(4)}</strong></td>
                                            <td><strong>${result.classification_report['weighted avg'].recall.toFixed(4)}</strong></td>
                                            <td><strong>${result.classification_report['weighted avg']['f1-score'].toFixed(4)}</strong></td>
                                            <td><strong>${result.classification_report['weighted avg'].support}</strong></td>
                                        </tr>
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    `;
    
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

// Display comparison results
function displayComparisonResults(results) {
    const resultsSection = document.getElementById('resultsSection');
    const resultsContent = document.getElementById('resultsContent');
    
    // Find best algorithm
    const bestAlgorithm = results.reduce((best, current) => 
        current.accuracy > best.accuracy ? current : best
    );
    
    resultsContent.innerHTML = `
        <div class="fade-in">
            <h4 class="mb-4">
                <i class="fas fa-balance-scale me-2"></i>
                Algorithm Comparison Results
            </h4>
            
            <div class="alert alert-success mb-4">
                <i class="fas fa-trophy me-2"></i>
                <strong>Best Algorithm:</strong> ${bestAlgorithm.name} with ${(bestAlgorithm.accuracy * 100).toFixed(2)}% accuracy
            </div>
            
            <div class="card">
                <div class="card-header bg-primary text-white">
                    <h5 class="mb-0">
                        <i class="fas fa-table me-2"></i>
                        Performance Comparison
                    </h5>
                </div>
                <div class="card-body">
                    <div class="comparison-table">
                        <table class="table table-hover mb-0">
                            <thead>
                                <tr>
                                    <th>Algorithm</th>
                                    <th>Accuracy</th>
                                    <th>Precision</th>
                                    <th>Recall</th>
                                    <th>F1-Score</th>
                                </tr>
                            </thead>
                            <tbody>
                                ${results.map(result => `
                                    <tr ${result.name === bestAlgorithm.name ? 'class="table-success"' : ''}>
                                        <td>
                                            <strong>${result.name}</strong>
                                            ${result.name === bestAlgorithm.name ? '<i class="fas fa-crown ms-2 text-warning"></i>' : ''}
                                        </td>
                                        <td>${(result.accuracy * 100).toFixed(2)}%</td>
                                        <td>${result.precision.toFixed(4)}</td>
                                        <td>${result.recall.toFixed(4)}</td>
                                        <td>${result.f1.toFixed(4)}</td>
                                    </tr>
                                `).join('')}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>
    `;
    
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

// Predict single sample
async function predictSingle() {
    if (!currentModel) {
        showError('Please train a model first by selecting an algorithm');
        return;
    }
    
    const featuresInput = document.getElementById('featuresInput').value.trim();
    
    if (!featuresInput) {
        showError('Please enter feature values');
        return;
    }
    
    try {
        const features = featuresInput.split(',').map(x => parseFloat(x.trim()));
        
        if (features.length !== 60) {
            showError('Please enter exactly 60 feature values');
            return;
        }
        
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ features: features })
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayPredictionResult(data.result);
        } else {
            showError('Error making prediction: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        showError('Invalid input format. Please enter numeric values separated by commas.');
    }
}

// Predict batch
async function predictBatch() {
    if (!currentModel) {
        showError('Please train a model first by selecting an algorithm');
        return;
    }
    
    const fileInput = document.getElementById('fileInput');
    const file = fileInput.files[0];
    
    if (!file) {
        showError('Please select a CSV file');
        return;
    }
    
    const formData = new FormData();
    formData.append('file', file);
    
    try {
        const response = await fetch('/predict_batch', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayBatchPredictionResults(data.results, data.csv_data);
        } else {
            showError('Error processing batch prediction: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        showError('Error uploading file');
    }
}

// Display prediction result
function displayPredictionResult(result) {
    const predictionResults = document.getElementById('predictionResults');
    const isRock = result.prediction === 'ROCK';
    
    predictionResults.innerHTML = `
        <div class="prediction-result ${isRock ? 'prediction-rock' : 'prediction-mine'} fade-in">
            <div class="row align-items-center">
                <div class="col-md-6">
                    <h4 class="mb-3">
                        <i class="fas fa-${isRock ? 'mountain' : 'bomb'} me-2"></i>
                        Prediction: ${result.prediction}
                    </h4>
                    <p class="mb-0">Using model: <strong>${currentModel}</strong></p>
                </div>
                <div class="col-md-6">
                    ${result.confidence.rock !== null ? `
                        <div class="mb-2">
                            <small>Rock Confidence: ${(result.confidence.rock * 100).toFixed(1)}%</small>
                            <div class="confidence-bar">
                                <div class="confidence-fill confidence-rock" 
                                     style="width: ${result.confidence.rock * 100}%"></div>
                            </div>
                        </div>
                        <div class="mb-2">
                            <small>Mine Confidence: ${(result.confidence.mine * 100).toFixed(1)}%</small>
                            <div class="confidence-bar">
                                <div class="confidence-fill confidence-mine" 
                                     style="width: ${result.confidence.mine * 100}%"></div>
                            </div>
                        </div>
                    ` : '<p class="mb-0">Confidence scores not available</p>'}
                </div>
            </div>
        </div>
    `;
    
    predictionResults.style.display = 'block';
    predictionResults.scrollIntoView({ behavior: 'smooth' });
}

// Display batch prediction results
function displayBatchPredictionResults(results, csvData) {
    const predictionResults = document.getElementById('predictionResults');
    
    predictionResults.innerHTML = `
        <div class="fade-in">
            <h4 class="mb-3">
                <i class="fas fa-table me-2"></i>
                Batch Prediction Results
            </h4>
            
            <div class="alert alert-info mb-3">
                <i class="fas fa-info-circle me-2"></i>
                Processed ${results.length} samples using <strong>${currentModel}</strong>
            </div>
            
            <div class="table-responsive mb-3">
                <table class="table table-striped">
                    <thead>
                        <tr>
                            <th>Sample</th>
                            <th>Prediction</th>
                            <th>Rock Confidence</th>
                            <th>Mine Confidence</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${results.slice(0, 10).map((result, index) => `
                            <tr>
                                <td>${index + 1}</td>
                                <td>
                                    <span class="badge ${result.prediction === 'ROCK' ? 'bg-primary' : 'bg-danger'}">
                                        ${result.prediction}
                                    </span>
                                </td>
                                <td>${result.confidence.rock ? (result.confidence.rock * 100).toFixed(1) + '%' : 'N/A'}</td>
                                <td>${result.confidence.mine ? (result.confidence.mine * 100).toFixed(1) + '%' : 'N/A'}</td>
                            </tr>
                        `).join('')}
                    </tbody>
                </table>
            </div>
            
            ${results.length > 10 ? `<p class="text-muted">Showing first 10 results of ${results.length} total</p>` : ''}
            
            <div class="d-flex gap-2">
                <button class="btn btn-success" onclick="downloadResults('${btoa(csvData)}')">
                    <i class="fas fa-download me-2"></i>
                    Download Results CSV
                </button>
                <button class="btn btn-outline-secondary" onclick="clearBatchResults()">
                    <i class="fas fa-times me-2"></i>
                    Clear Results
                </button>
            </div>
        </div>
    `;
    
    predictionResults.style.display = 'block';
    predictionResults.scrollIntoView({ behavior: 'smooth' });
}

// Download results CSV
function downloadResults(base64Data) {
    const data = atob(base64Data);
    const blob = new Blob([data], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'sonar_predictions.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
}

// Clear batch results
function clearBatchResults() {
    document.getElementById('predictionResults').style.display = 'none';
    document.getElementById('fileInput').value = '';
}

// Show loading modal
function showLoadingModal() {
    const modal = new bootstrap.Modal(document.getElementById('loadingModal'));
    modal.show();
}

// Hide loading modal
function hideLoadingModal() {
    const modal = bootstrap.Modal.getInstance(document.getElementById('loadingModal'));
    if (modal) {
        modal.hide();
    }
}

// Show error message
function showError(message) {
    const alertDiv = document.createElement('div');
    alertDiv.className = 'alert alert-danger alert-dismissible fade show';
    alertDiv.innerHTML = `
        <i class="fas fa-exclamation-triangle me-2"></i>
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    
    // Insert at the top of the container
    const container = document.querySelector('.container');
    container.insertBefore(alertDiv, container.firstChild);
    
    // Auto-dismiss after 5 seconds
    setTimeout(() => {
        if (alertDiv.parentNode) {
            alertDiv.remove();
        }
    }, 5000);
}

// Utility function to format numbers
function formatNumber(num, decimals = 2) {
    return parseFloat(num).toFixed(decimals);
}
