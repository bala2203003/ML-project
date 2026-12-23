sudo apt-get update; sudo apt-get install -y zstd
curl -fsSL https://ollama.com/install.sh | sh
ollama serve > /dev/null 2>&1 &
sleep 5
ollama pull llama3.2:1b
pip install scikit-learn
python log_assistant.py
