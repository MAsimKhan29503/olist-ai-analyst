CREATE ROLE ai_reader LOGIN PASSWORD :'ai_pw';

GRANT USAGE ON SCHEMA ai_views TO ai_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA ai_views TO ai_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA ai_views GRANT SELECT ON TABLES TO ai_reader;

ALTER ROLE ai_reader SET search_path = ai_views;
ALTER ROLE ai_reader SET statement_timeout = '5s';
ALTER ROLE ai_reader SET default_transaction_read_only = on;