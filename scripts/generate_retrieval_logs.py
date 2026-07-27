import psycopg2
from psycopg2.extras import execute_values
import pandas as pd
import numpy as np
import uuid
import os
from dotenv import load_dotenv

load_dotenv()
rng = np.random.default_rng(42)

def generate_logs():
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"), database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"), password=os.getenv("DB_PASS"),
        port=os.getenv("DB_PORT")
    )
    
    # 1. Sample 10% of memories to act as the pool for retrieval logs
    memories_df = pd.read_sql("SELECT memory_id, node_id, created_at FROM memories", conn)
    sample_df = memories_df.sample(frac=0.10, random_state=42)
    
    n = len(sample_df)
    
    # 2. Generate timestamps and interaction data
    # Logs occur 0 to 30 days after the memory creation
    retrieved_at = sample_df['created_at'] + pd.to_timedelta(rng.integers(0, 30, n), unit='D')
    
    logs_df = pd.DataFrame({
        'log_id': [str(uuid.uuid4()) for _ in range(n)],
        'memory_id': sample_df['memory_id'],
        'node_id': sample_df['node_id'],
        'retrieved_at': retrieved_at,
        'interaction_type': rng.choice(['RECALL', 'REFINE', 'INSPECT'], n),
        'feedback_score': rng.uniform(-1.0, 1.0, n).round(1)
    })
    
    # 3. Bulk insert
    cursor = conn.cursor()
    columns = list(logs_df.columns)
    query = f"INSERT INTO retrieval_logs ({','.join(columns)}) VALUES %s"
    data = [tuple(x) for x in logs_df.to_numpy()]
    
    execute_values(cursor, query, data)
    conn.commit()
    print(f"SUCCESS: Generated {n} retrieval logs.")
    cursor.close()
    conn.close()

if __name__ == "__main__":
    generate_logs()