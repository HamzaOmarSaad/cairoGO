"""Build customer_history.csv (customer_id,completed_trips) for policy.py.
python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv."""
import sys, pandas as pd
pack = sys.argv[1]
# TODO: read trips.csv and recent_labelled.csv, keep request_failed == 0, count per customer_id, save customer_history.csv next to policy.py
raise NotImplementedError("TODO: read trips.csv and recent_labelled.csv, keep request_failed ")
print("wrote customer_history.csv")
