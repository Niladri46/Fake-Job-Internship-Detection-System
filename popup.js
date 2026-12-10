document.addEventListener('DOMContentLoaded', () => {
    const scanButton = document.getElementById('scanButton');
    const resultContainer = document.getElementById('resultContainer');

    if (scanButton) {
        scanButton.addEventListener('click', async () => {
            resultContainer.innerHTML = "Analyzing current page...";

            chrome.tabs.query({ active: true, currentWindow: true }, async (tabs) => {
                const currentTab = tabs[0];
                const jobUrl = currentTab.url;

                try {
                    const response = await fetch('http://localhost:5000/predict-url', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json'
                        },
                        body: JSON.stringify({ url: jobUrl })
                    });

                    const data = await response.json();

                    if (data.status === 'success') {
                        const isFraud = data.prediction === 'Fraudulent';
                        resultContainer.innerHTML = `
                            <div style="color: ${isFraud ? '#d93025' : '#188038'}; font-weight: bold;">
                                Prediction: ${data.prediction}
                            </div>
                            <div>Confidence: ${data.confidence}%</div>
                            <div style="font-size: 11px; color: #5f6368; margin-top: 4px;">${data.title}</div>
                        `;
                    } else {
                        resultContainer.innerHTML = `<span style="color: red;">Error: ${data.message || 'Unknown error'}</span>`;
                    }
                } catch (error) {
                    console.error('Connection failed:', error);
                    resultContainer.innerHTML = `<span style="color: red;">Error: Cannot connect to Python backend on port 5000. Is python app.py running?</span>`;
                }
            });
        });
    }
});