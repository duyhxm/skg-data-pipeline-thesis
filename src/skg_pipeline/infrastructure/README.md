# Infrastructure Package

This package contains cross-cutting technical concerns and adapters that interface with external systems. It follows Hexagonal Architecture principles, though ports are increasingly co-located with their respective modules in Phase 2.

## Components

| Component | Description |
|-----------|-------------|
| `persistence/` | MongoDB repository layer and core database operations |
| `storage/` | Object storage adapters (e.g., Google Drive for Phase 2) |
| `logging/` | Structured JSON logging framework |
| `ontology/` | RDF ontology definitions (.ttl) for Graph Export (Stage 6) |
| `base_clients/` | Base clients for external APIs (e.g., LLM servers for Stage 5) |

## Dependencies

- **Allowed dependencies**: Core libraries, Pydantic, driver libraries (PyMongo, requests, etc.).
- **Prohibited dependencies**: Infrastructure code must **never** import from `app/` or `modules/` to prevent circular dependencies and maintain the Hexagonal boundary.

## Design Reference

See [Architecture Overview](../../../docs/designs/architecture-overview.md) for details on how infrastructure interacts with the module layer in Phase 2.
