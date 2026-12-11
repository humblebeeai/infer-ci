#!/bin/sh
# serve: the dashboard on port 8000.  check: the acceptance check (13 of 13).
set -e
cd /handover
case "${1:-serve}" in
  serve) exec python -m uvicorn main:app --app-dir app --host 0.0.0.0 --port 8000 ;;
  check) python run_config.py --acceptance /tmp/export && exec python tests/compare.py /tmp/export ;;
  *) exec "$@" ;;
esac
