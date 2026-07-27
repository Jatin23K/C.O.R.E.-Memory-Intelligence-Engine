import json
import os

# Updated pool of 20 tags reflecting "Digital Friend" dynamics
topic_pool = [
    # Life Contexts
    "work", "education", "hobbies", "personal_growth", "finance",
    
    # Emotional/Social Depth
    "venting", "joy", "reflection", "anxiety", "gratitude",
    
    # Relationship/Human Connection
    "family", "friendship", "romance", "mentorship", "nostalgia",
    
    # Lifestyle/Maintenance
    "health", "fitness", "travel", "chores", "planning"
]

if __name__ == '__main__':
    os.makedirs('pools', exist_ok=True)
    with open('pools/topic_tags.json', 'w') as f:
        json.dump(topic_pool, f)
    print("Pool generated: pools/topic_tags.json")