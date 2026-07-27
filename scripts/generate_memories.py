import psycopg2
from psycopg2.extras import execute_values
import pandas as pd
import numpy as np
import uuid
import json
import os
from dotenv import load_dotenv

load_dotenv()
rng = np.random.default_rng(42)

# Load the text pool
with open('pools/topic_tags.json', 'r') as f:
    topic_tags_pool = json.load(f)

# Blueprint configuration
CONFIG = {
    'distributions': {
        'mobile': {
            'interaction_depth_lam': 2.5,
            'importance_a': 2, 'importance_b': 6,
            'decisions': ['BIN', 'DECAY', 'KEEP'],
            'weights': [0.70, 0.25, 0.05]
        },
        'desktop': {
            'interaction_depth_lam': 15.0,
            'importance_a': 6, 'importance_b': 2,
            'decisions': ['BIN', 'DECAY', 'KEEP'],
            'weights': [0.10, 0.30, 0.60]
        },
        'home_hub': {
            'interaction_depth_lam': 5.0,
            'importance_mu': 0.5, 'importance_sigma': 0.1,
            'decisions': ['BIN', 'DECAY', 'KEEP'],
            'weights': [0.40, 0.50, 0.10]
        }
    },
    'date_range': ('2026-01-01', '2026-07-01'),
    'rows_per_node': 5000 
}

def generate_memories():
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"), database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"), password=os.getenv("DB_PASS"),
        port=os.getenv("DB_PORT")
    )
    
    nodes_df = pd.read_sql("SELECT node_id, node_type, parent_node_id FROM nodes", conn)
    all_memories = []
    
    for _, node in nodes_df.iterrows():
        n = CONFIG['rows_per_node']
        node_id = node['node_id']
        nt = node['node_type']
        
        behavior = 'mobile' if nt in ['mobile', 'earphone', 'smartwatch'] else \
                   ('desktop' if nt in ['desktop', 'microphone'] else 'home_hub')
        
        params = CONFIG['distributions'][behavior]
        
        depth = rng.poisson(lam=params['interaction_depth_lam'], size=n)
        if behavior == 'home_hub':
            importance = rng.normal(params['importance_mu'], params['importance_sigma'], n)
        else:
            importance = rng.beta(params['importance_a'], params['importance_b'], n)
            
        decisions = rng.choice(params['decisions'], n, p=params['weights'])
        
        # Temporal Cycles: Updated to 'D' to resolve depreciation
        base_days = rng.integers(0, 180, n)
        hours = rng.choice(range(24), n, p=np.ones(24)/24)
        created_at = pd.to_datetime('2026-01-01') + pd.to_timedelta(base_days, unit='D') + pd.to_timedelta(hours, unit='h')
        
        # Constraint Satisfaction: Updated to 'D'
        last_scored = created_at + pd.to_timedelta(rng.integers(0, 14, n), unit='D')
        
        df = pd.DataFrame({
            'memory_id': [str(uuid.uuid4()) for _ in range(n)],
            'node_id': node_id,
            'parent_node_id': node['parent_node_id'],
            'topic_tag': rng.choice(topic_tags_pool, n),
            'interaction_depth': np.clip(depth, 1, 100),
            'initial_importance': np.clip(importance, 0, 1).round(2),
            'cron_decision': decisions,
            'created_at': created_at,
            'last_scored_at': last_scored
        })
        
        # Fix UUID Datatype Mismatch: Cast NaN to None (SQL NULL)
        df['parent_node_id'] = df['parent_node_id'].replace({np.nan: None})
        
        all_memories.append(df)

    final_df = pd.concat(all_memories)
    
    cursor = conn.cursor()
    columns = list(final_df.columns)
    query = f"INSERT INTO memories ({','.join(columns)}) VALUES %s"
    
    # Use to_dict('split')['data'] or to_numpy() ensuring None handling
    data = final_df.where(pd.notnull(final_df), None).values.tolist()
    
    execute_values(cursor, query, data)
    conn.commit()
    print(f"SUCCESS: Generated {len(final_df)} rows in memories table.")
    cursor.close()
    conn.close()

if __name__ == "__main__":
    generate_memories()