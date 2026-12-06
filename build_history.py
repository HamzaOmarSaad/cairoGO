"""Build customer_history.csv (customer_id,completed_trips) for policy.py.
python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv."""
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
pack = sys.argv[1]

trips = pd.read_csv(os.path.join(pack, "trips.csv"), usecols=["customer_id", "request_failed"])
recent = pd.read_csv(os.path.join(pack, "recent_labelled.csv"), usecols=["customer_id", "request_failed"])

all_df = pd.concat([trips, recent], ignore_index=True)
completed = all_df[all_df["request_failed"] == 0]

history = (
    completed.groupby("customer_id")
    .size()
    .reset_index(name="completed_trips")
)

history.to_csv(os.path.join(HERE, "customer_history.csv"), index=False)
print("wrote customer_history.csv")
