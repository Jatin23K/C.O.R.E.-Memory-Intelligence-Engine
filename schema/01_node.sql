CREATE TABLE nodes (
    node_id UUID PRIMARY KEY,
    node_role VARCHAR(20) NOT NULL CHECK (node_role IN ('parent', 'peripheral')),
    node_type VARCHAR(20) NOT NULL CHECK (node_type IN ('mobile', 'desktop', 'home_hub', 'earphone', 'smartwatch', 'microphone')),
    hardware_tier INT NOT NULL CHECK (hardware_tier IN (1, 2, 3)),
    parent_node_id UUID REFERENCES nodes(node_id),
    registered_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
