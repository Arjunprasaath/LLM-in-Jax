import glob
import numpy as np
from tqdm import tqdm
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent

BOS_ID = 256
EOS_ID = 257
VOCAB_SIZE = 258 # 0 - 255 + BOS = 256 + EOS = 257

def process_byte_split(parquet_files, output_bin_path, batch_size = 4096):
    output_bin_path = Path(output_bin_path)
    output_bin_path.parent.mkdir(parents = True, exist_ok = True)
    print(f"\nProcessing {len(parquet_files)} files ->  {output_bin_path}")
    
    total_tokens = 0
    bos = np.array([BOS_ID], dtype = np.uint16)
    eos = np.array([EOS_ID], dtype = np.uint16)

    with open(output_bin_path, "wb") as f:
        for pfile in tqdm(parquet_files, desc = "Parquet files"):
            table = pq.read_table(pfile, columns = ["text"])
            texts = table["text"].to_pylist()

            for i in range(0, len(texts), batch_size):
                batch_text = [t for t in texts[i : i + batch_size] if t and not t.isspace()]
                if not batch_text:
                    continue
                
                chunks = []
                for text in batch_text:
                    raw_bytes = np.frombuffer(text.encode("utf-8"), dtype = np.uint8).astype(np.uint16)
                    chunks.append(bos)
                    chunks.append(raw_bytes)
                    chunks.append(eos)
                
                arr = np.concatenate(chunks)
                arr.tofile(f)
                total_tokens += len(arr)
    
    size_mb = output_bin_path.stat().st_size / (1024 ** 2)
    print(f"Finished {output_bin_path.name}: {total_tokens:,} bytes / tokens ({size_mb:.2f}) MB")
    return total_tokens

if __name__ == "__main__":
    WEB_WIKI_TRAIN = sorted(glob.glob(str(ROOT / "datasets/preprocessed_combined/train_split/*.parquet")))
    WEB_WIKI_TEST = sorted(glob.glob(str(ROOT / "datasets/preprocessed_combined/test_split/*.parquet")))
    MATH_TRAIN = sorted(glob.glob(str(ROOT / "datasets/preprocessed_finemath/train_split/*.parquet")))
    MATH_TEST = sorted(glob.glob(str(ROOT / "datasets/preprocessed_finemath/test_split/*.parquet")))

    DATA_DIR = ROOT / "data_bin_bytes"
    process_byte_split(WEB_WIKI_TRAIN, DATA_DIR / "web_wiki_train.bin")
    process_byte_split(WEB_WIKI_TEST, DATA_DIR / "web_wiki_test.bin")
    process_byte_split(MATH_TRAIN, DATA_DIR / "math_train.bin")
    process_byte_split(MATH_TEST, DATA_DIR / "math_test.bin")
