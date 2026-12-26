import uuid
import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()

def connect_to_central_db():
    try:
        return psycopg2.connect(
            host=os.getenv("DB_HOST"),
            database=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASS"),
            port=os.getenv("DB_PORT")
        )
    except Exception as e:
        print(f"FAILED: {e}")
        return None

def register_core_nodes(conn):
    cursor = conn.cursor()
    
    print("Generating hardware UUIDs...")
    # 1. Define Parent Nodes
    mobile_id = str(uuid.uuid4())
    desktop_id = str(uuid.uuid4())
    home_hub_id = str(uuid.uuid4())
    
    # 2. Define Sub-Nodes
    earphone_id = str(uuid.uuid4())
    smartwatch_id = str(uuid.uuid4())
    mic_id = str(uuid.uuid4())

    insert_query = """
    INSERT INTO nodes (node_id, node_role, node_type, hardware_tier, parent_node_id)
    VALUES (%s, %s, %s, %s, %s)
    ON CONFLICT (node_id) DO NOTHING;
    """
    
    try:
        # Desktop: Tier 1, Mobile: Tier 2, Home Hub: Tier 3
        cursor.execute(insert_query, (desktop_id, 'parent', 'desktop', 1, None))
        cursor.execute(insert_query, (mobile_id, 'parent', 'mobile', 2, None))
        cursor.execute(insert_query, (home_hub_id, 'parent', 'home_hub', 3, None))

        # Insert Peripherals (All Tier 3)
        cursor.execute(insert_query, (mic_id, 'peripheral', 'microphone', 3, desktop_id))
        cursor.execute(insert_query, (earphone_id, 'peripheral', 'earphone', 3, mobile_id))
        cursor.execute(insert_query, (smartwatch_id, 'peripheral', 'smartwatch', 3, mobile_id))
        
        conn.commit()
        print("SUCCESS: Registered 3 Parent Nodes and 3 Sub-Nodes in the database.")
        
        return {
            "mobile": mobile_id,
            "desktop": desktop_id,
            "home_hub": home_hub_id,
            "earphone": earphone_id,
            "smartwatch": smartwatch_id,
            "mic": mic_id
        }
    except Exception as e:
        conn.rollback()
        print(f"FAILED to insert nodes: {e}")
        return None
    finally:
        cursor.close()

if __name__ == "__main__":
    db_conn = connect_to_central_db()
    if db_conn:
        node_registry = register_core_nodes(db_conn)
        db_conn.close()