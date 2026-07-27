CREATE TABLE retrieval_logs (
    log_id UUID PRIMARY KEY,
    memory_id UUID NOT NULL REFERENCES memories(memory_id),
    node_id UUID NOT NULL REFERENCES nodes(node_id),
    retrieved_at TIMESTAMP WITHOUT TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    interaction_type VARCHAR(20) NOT NULL,
    feedback_score NUMERIC(2,1)
);

CREATE INDEX idx_retrieval_logs_memory_id ON retrieval_logs(memory_id);
CREATE INDEX idx_retrieval_logs_node_id ON retrieval_logs(node_id);