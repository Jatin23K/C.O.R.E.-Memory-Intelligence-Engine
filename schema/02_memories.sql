CREATE TABLE memories (
    memory_id UUID PRIMARY KEY,
    node_id UUID NOT NULL REFERENCES nodes(node_id),
    parent_node_id UUID REFERENCES nodes(node_id),
    topic_tag VARCHAR(30) NOT NULL DEFAULT 'uncategorized',
    created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    interaction_depth INT NOT NULL CHECK (interaction_depth > 0),
    initial_importance NUMERIC(3,2) NOT NULL CHECK (initial_importance >= 0 AND initial_importance <= 1),
    is_dirty BOOLEAN NOT NULL DEFAULT FALSE,
    last_scored_at TIMESTAMP WITHOUT TIME ZONE,
    cron_decision VARCHAR(10) CHECK (cron_decision IN ('KEEP', 'DECAY', 'BIN'))
);

CREATE INDEX idx_memories_node_id ON memories(node_id);
CREATE INDEX idx_memories_parent_node ON memories(parent_node_id);