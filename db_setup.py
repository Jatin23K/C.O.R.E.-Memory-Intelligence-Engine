import psycopg2
import os
from dotenv import load_dotenv

# Load credentials from .env file
load_dotenv()

def connect_to_central_db():
    print("Attempting to connect to Central Node (PostgreSQL)...")
    try:
        conn = psycopg2.connect(
            host=os.getenv("DB_HOST"),
            database=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASS"),
            port=os.getenv("DB_PORT")
        )
        print("SUCCESS: Connection established to C.O.R.E. Central PostgreSQL.")
        return conn
    except Exception as e:
        print(f"FAILED: Could not connect to the database. Error:\n{e}")
        return None

if __name__ == "__main__":
    # Test the connection
    connection = connect_to_central_db()
    
    if connection:
        # We will add the Node UUID insertion logic here next
        connection.close()
        print("Connection closed cleanly.")