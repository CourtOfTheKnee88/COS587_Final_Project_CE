PROCESSED="data/processed"
RAW="data/raw

set -e  # Exit on any error

echo "======================================"
echo "COS587 Final Project Script"
echo "======================================"
echo ""

# Check for conda
if ! command -v conda &> /dev/null; then
    echo "Error: conda not found. Please install Anaconda or Miniconda."
    exit 1
fi

eval "$(conda shell.bash hook)"
conda activate COS587-FINAL

echo "Installing dependencies..."
pip install -r requirements.txt

echo "======================================"
echo "Preforming Preprocessing Steps"
echo "======================================"

echo "Building the Collection"
python scripts/build_collections.py
wait

echo "Building the index"
python src/index/index.py
wait

echo "======================================"
echo "Running BM25"
echo "======================================"

echo "======================================"
echo "Running Re-ranker"
echo "======================================"



