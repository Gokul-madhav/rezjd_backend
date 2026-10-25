"""Phase 2 Job Intelligence Engine services.

Layout:
* ``http_client``      bounded, retrying HTTP GET for connectors
* ``base_connector``   connector contract + NormalizedJob record
* ``greenhouse_connector`` / ``lever_connector``  permitted public ATS boards
* ``normalization``    shared field normalization, HTML sanitizing, hashing
* ``skills_vocab``     controlled skill vocabulary + alias map
* ``deduplication``    deterministic duplicate resolution
* ``ingestion_service`` idempotent upsert, staleness and run bookkeeping
* ``search_service``   filtered/sorted/paginated queries
* ``matching_service`` explainable baseline scoring
* ``recommendation_service`` ranking on top of matching
"""
