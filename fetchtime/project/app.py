import psycopg2
import requests
import json
from datetime import datetime
import os
import time
import firebase_admin
from firebase_admin import credentials
from firebase_admin import firestore
import re
from supabase import create_client, Client
import gzip
import io
import http.client

import sys
from typing import Optional
from prometheus_client import Counter, Histogram, Gauge, values

# ---------------------------------------------------------------------------
#                    Prometheus metrics
# ---------------------------------------------------------------------------
# Every pull is its own short-lived process (one Ofelia job per airport), and
# prometheus_client's multiprocess mode keys its on-disk files by PID. Nothing
# ever deletes them, so the directory grew by a few files per run -- ~350k
# files after five weeks -- and every scrape re-reads all of them. A scrape
# took 9s, past the gateway's 6s read timeout, so /api/v1/metrics answered 504.
#
# Keying the files by entry point (cph-fetch, dus-fetch, ...) instead of PID
# bounds the file count at a handful. A later run of the same job reopens its
# file and continues the counters, which is what a counter across restarts
# should do. Jobs for different airports never share a file, and one airport's
# runs never overlap (5-minute schedule, seconds per run).
#
# Must run before the first metric is created; it only applies when the
# multiprocess directory is configured, as it is in the container.
def _metrics_process_id() -> str:
    return os.path.basename(sys.argv[0]) or "fetchtime"


if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
    values.ValueClass = values.MultiProcessValue(_metrics_process_id)


_PULL_TOTAL = Counter(
    "airport_pull_total",
    "Total number of airport data pulls",
    ["airport", "status"],  # status: 'success' or 'failure'
)
_PULL_DURATION = Histogram(
    "airport_pull_duration_seconds",
    "Duration of airport data pulls in seconds",
    ["airport"],
    buckets=[0.5, 1, 2, 5, 10, 30, 60],
)
_QUEUE_MINUTES = Gauge(
    "airport_queue_minutes",
    "Current security queue wait time in minutes",
    ["airport"],
    multiprocess_mode="mostrecent",
)
_LAST_PULL_TIMESTAMP = Gauge(
    "airport_last_pull_timestamp_seconds",
    "Unix timestamp of the last successful data pull",
    ["airport"],
    multiprocess_mode="mostrecent",
)


def _track(airport_code: str):
    """Decorator that records pull duration and success/failure for an airport."""
    def decorator(fn):
        def wrapper(*args, **kwargs):
            start = time.time()
            try:
                result = fn(*args, **kwargs)
                _PULL_TOTAL.labels(airport=airport_code, status="success").inc()
                return result
            except Exception:
                _PULL_TOTAL.labels(airport=airport_code, status="failure").inc()
                raise
            finally:
                _PULL_DURATION.labels(airport=airport_code).observe(time.time() - start)
        wrapper.__name__ = fn.__name__
        return wrapper
    return decorator

# ---------------------------------------------------------------------------
#                    Supabase (server-to-server) client
# ---------------------------------------------------------------------------
# Use the service role key for backend jobs. This bypasses RLS and
# avoids any need to call sign_in/sign_out on each run.
SUPABASE_URL = os.environ.get("SUPABASE_URL")
# Prefer an explicit service-role env var; fall back to SUPABASE_KEY if you already
# store the service key there.
SUPABASE_SERVICE_ROLE_KEY = (
    os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("SUPABASE_KEY")
)

supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


# This function performs a healthcheck.
def healthcheck_perform(HEALTHCHECK):
    if HEALTHCHECK == "NULL":
        # If no healthcheck is provided, skip it and return a message
        healthcheck_result = "Skipping. Healthcheck not configured"
    else:
        # Otherwise attempt to do the healthcheck by sending an HTTP GET request to the healthcheckurl
        healthcheckurl=(str("https://hc-ping.com/")+str(HEALTHCHECK))
        requests.get(healthcheckurl, timeout=10)
        # Return a message indicating the healthcheck was submitted successfully
        healthcheck_result = "Healthcheck submitted"
    # Return the result of the function: whether the healthcheck was successful or not
    return healthcheck_result

# This function writes data to a Postgres database.
def database_write(queue, timestamp, airport):
    # Get environment variables
    POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD")
    POSTGRES_DB = os.environ.get("POSTGRES_DB")
    POSTGRES_USER = os.environ.get("POSTGRES_USER")
    POSTGRES_PORT = os.environ.get("POSTGRES_PORT")
    POSTGRES_HOST = os.environ.get("POSTGRES_HOST")
    
    database_write_result = "Failed to write to database. No error registered."
    connection = None

    try:
        # Create a connection to the database
        connection = psycopg2.connect(user=POSTGRES_USER,
                                      password=POSTGRES_PASSWORD,
                                      host=POSTGRES_HOST,
                                      port=POSTGRES_PORT,
                                      database=POSTGRES_DB)
        cursor = connection.cursor()

        # Define query and values to be inserted
        postgres_insert_query = """ INSERT INTO waitingtime (queue, timestamp, airport) VALUES (%s,%s,%s)"""
        record_to_insert = (queue, timestamp, airport)
        
        # Execute and commit
        cursor.execute(postgres_insert_query, record_to_insert)
        connection.commit()
        
        database_write_result = "Database write complete"
        
    except Exception as e:
        # Catch exceptions if any
        database_write_result = (f"An error occurred: {e}")

    finally:
        # Closing the database connection
        if connection is not None:
            connection.close()

            
    return database_write_result

# ---------------------------------------------------------------------------
#                    Common post‑processing helper
# ---------------------------------------------------------------------------
def process_airport_result(
    queue: int,
    airport: str,
    healthcheck_id: str,
    timestamp: Optional[str] = None,
) -> None:
    """
    Centralised post‑processing for every airport function.

    It writes results to Postgres, Firebase and Supabase, pings the
    health‑check endpoint and reports a concise summary to stdout.

    Parameters
    ----------
    queue : int
        Waiting time in minutes.
    airport : str
        Three‑letter IATA airport code.
    healthcheck_id : str
        HealthChecks.io ping ID, or ``"NULL"`` to skip the ping.
    timestamp : str, optional
        ISO‑8601 timestamp.  If omitted, the current UTC time is used.
    """
    if timestamp is None:
        timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")

    database_status = database_write(queue, timestamp, airport)
    firebase_status = firebase_write(airport)
    supabase_status = supabase_write(queue, timestamp, airport)
    healthcheck_status = healthcheck_perform(healthcheck_id)

    _QUEUE_MINUTES.labels(airport=airport).set(queue)
    _LAST_PULL_TIMESTAMP.labels(airport=airport).set(time.time())

    print(
        f"Airport {airport} was completed with the following status. "
        f"Database: {database_status}. Firebase: {firebase_status}. "
        f"Supabase: {supabase_status}. Healthcheck: {healthcheck_status}. "
        f"Queue is {queue} at {timestamp}"
    )


def supabase_write(queue, timestamp, airport):
    try:
        # Direct server-to-server write using the service role client
        _, _ = (
            supabase
            .table('waitingtime')
            .insert({"queue": queue, "timestamp": timestamp, "airport": airport})
            .execute()
        )
        supabase_write_status = "Supabase write completed"
    except Exception as e:
        supabase_write_status = f"Supabase write failed with error: {e}"
    return supabase_write_status

    
# This function writes data to Firebase database.
def firebase_write(airport):
    CPHAPI_HOST = os.environ.get("CPHAPI_HOST") 
    GOOGLE_APPLICATION_CREDENTIALS = '/home/user/app/keyfile.json'
    
    # authenticate the credential with Firebase
    cred = credentials.Certificate(GOOGLE_APPLICATION_CREDENTIALS)
    firebase_admin.initialize_app(cred)
    db = firestore.client()
    # create url for getting data from CPH API by appending airport code (three-letter code)
    apiurl=(str(CPHAPI_HOST)+str("?order=id.desc&limit=1&airport=eq.")+str(airport))
    
    # read data fetched from API endpoint using urllib.request.urlopen and store it in data    
    response = requests.get(apiurl)
    data = response.json()
    aDict = data[0]
        
    # create a dictionary object with keys 'id', 'queue', 'timestamp' and 'airport' and their respective values
    data = {
            u'id': str(aDict['id']),
            u'queue': str(aDict['queue']),
            u'timestamp': str(aDict['timestamp']),
            u'airport': str(aDict['airport'])
        }
    
    try:
        # write the document to Firestore with id being the value associated with key id in dictionary data
        db.collection(u'waitingtimetest').document(str(aDict['id'])).set(data)
        firebase_write_status = "Firebase write completed"
    
    except Exception as e:
        firebase_write_status = f"Firebase write failed with error: {e}"
    
    return firebase_write_status

@_track("MUC")
def munich():
    healthcheck = os.environ.get("MUC_HEALTHCHECK") 
    airport = "MUC"
    airport_api = "https://www.passngr.de/info/generic/data/QueueWaitingTimeEDDM_en.json"
    
    # Use requests module to send a GET request to the airport API and retrieve waiting time information as JSON
    response = requests.get(airport_api)
    waitingtime = json.loads(response.text)
    
    # ------------------------------------------------------------------
    # Pick the *better* of the two Economy checkpoints (North vs South)
    # Normalise (convert “seconds” → minutes with ≥ 4‑min floor)
    # **only** if BOTH raw readings are > 20.
    # ------------------------------------------------------------------
    eco_ids = ("T2_Abflug_SIKO_ECO_NORD", "T2_Abflug_SIKO_ECO_SUED")
    raw_values: dict[str, int] = {}

    # Collect raw wait times for the two ECO queues
    for entry in waitingtime["queueTimes"]["current"]:
        qid = entry.get("queueId")
        if qid in eco_ids:
            raw = entry.get("projectedWaitTime")
            # Skip missing, zero or negative readings
            if raw is not None and raw > 0:
                raw_values[qid] = raw

    # Decide if we should normalise (treat numbers as SECONDS)
    normalise = len(raw_values) == 2 and all(val > 20 for val in raw_values.values())

    # Convert to minutes (with clamping) or keep as‑is
    eco_waits: list[int] = []
    for val in raw_values.values():
        if normalise:
            minutes = max(4, round(val / 60))
        else:
            minutes = round(val)
        eco_waits.append(minutes)

    # Use the shorter queue; default to 0 if none are valid
    queue = min(eco_waits) if eco_waits else 0

    process_airport_result(queue, airport, healthcheck)



@_track("IST")
def istanbul():
    healthcheck = os.environ.get("IST_HEALTHCHECK") 
    airport = "IST"
    airport_api = "https://www.istairport.com/umbraco/api/Checkpoint/GetWaitingTimes?culture=en-US"
    headers = {"Referer": "https://www.istairport.com/en/?locale=en"}

    
    # Use requests module to send a GET request to the airport API and retrieve waiting time information as JSON
    response = requests.get(airport_api, headers=headers)
    waitingtime = json.loads(response.text)
    numbers = waitingtime['result']['gateWaitTime']
    
    # Loop through data in the waiting time JSON until you find the relevant security checkpoint waiting time
    if isinstance(numbers, int):
        queue = numbers   # Assign a value to queue
    else:
        print("Error: Information not found in the JSON data.")
    process_airport_result(queue, airport, healthcheck)


@_track("LHR")
def heathrow():
    healthcheck = os.environ.get("LHR_HEALTHCHECK") 
    airport = "LHR"
    conn = http.client.HTTPSConnection("api-dp-prod.dp.heathrow.com")
    payload = ''
    headers = {
      'Origin': 'https://www.heathrow.com'
    }
    conn.request("GET", "/pihub/securitywaittime/ByTerminal/2?=null", payload, headers)
    res = conn.getresponse()
    data = res.read()
    
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
        decompressed_data = f.read()
    
    # Print the decompressed data
    response = (decompressed_data.decode('utf-8'))  # Assuming the decompressed data is a UTF-8 encoded string
    
    waitingtime = json.loads(response)
    for entry in waitingtime:
        for measurement in entry['queueMeasurements']:
            if measurement['name'] == 'maximumWaitTime':
                numbers = measurement['value']
                if isinstance(numbers, int):
                    queue = numbers   # Assign a value to queue
                else:
                    print("Error: Information not found in the JSON data.")
    process_airport_result(queue, airport, healthcheck)

# This function retrieves the waiting time at Frankfurt airport
@_track("FRA")
def frankfurt():
    # Define initial values
    healthcheck = os.environ.get("FRA_HEALTHCHECK") 
    airport = "FRA"
    airport_api = "https://www.frankfurt-airport.com/wartezeiten/appres/rest/waz?lang=en"
    
    # Use requests module to send a GET request to the airport API and retrieve waiting time information as JSON
    response = requests.get(airport_api)
    waitingtime = json.loads(response.text)
    
    # Loop through data in the waiting time JSON until you find the relevant security checkpoint waiting time
    for item in waitingtime["data"]:
        if item["ps"] == "Security checkpoint, Concourse A\r\nDeparture gates: A1 - A69":
            status = item["status"]
            break
    
    # Using regular expressions, extract the first number found in the checkpoint waiting time status string and convert it from a string to an integer
    numbers = list(map(int,re.findall('\d+', str(status))))
    
    # If the first element of the extracted number list is an integer, assign its value to a queue variable. Otherwise print an error message
    if isinstance(numbers[0], int):
        queue = numbers[0]
    else:
        print("Error: Information not found in the JSON data.")
    
    process_airport_result(queue, airport, healthcheck)

# This function retrieves the waiting time at Dusseldorf airport
@_track("DUS")
def dusseldorf():
    # Define initial values
    healthcheck = os.environ.get("DUS_HEALTHCHECK") 
    airport = "DUS"
    airport_api = "https://www.dus.com/api/sitecore/flightapi/WaitingTimes"
    headers = {"X-Requested-With": "XMLHttpRequest"}

    # Use requests module to send a GET request to the airport API and retrieve waiting time information as JSON
    response = requests.get(airport_api, headers=headers)
    waitingtime = json.loads(response.text)
    
    # Loop through data in the waiting time JSON until you find the relevant security checkpoint waiting time
    for item in waitingtime['data']:
        # check if the name in the current item equals 'Sicherheitskontrolle A'
        if item['name'] == 'Sicherheitskontrolle A':
            numbers = item['waitingTime']
            if isinstance(numbers, int):
                queue = numbers   # Assign a value to queue
            else:
                print("Error: Information not found in the JSON data.")
    
    if queue is None:
        print("Error: Value of 'queue' was not set. Message from website was ", waitingtime)
    else:
        process_airport_result(queue, airport, healthcheck)

# This function retrieves the waiting time at Copenhagen airport
@_track("CPH")
def copenhagen():
    healthcheck = os.environ.get("CPH_HEALTHCHECK")
    airport = "CPH"
    api_url = "https://cphwaitingtime.z6.web.core.windows.net/waitingtime.json"

    # Fetch data
    resp = requests.get(api_url)
    resp.raise_for_status()
    data = resp.json()

    # Raw strings (or None if missing)
    t2_raw = data.get("t2WaitingTimeInterval")
    t3_raw = data.get("t3WaitingTimeInterval")

    # Parse any string like "10-15", "> 20 min", "< 5", etc. → list of ints
    def parse_interval(s: str) -> list[int]:
        nums = re.findall(r"\d+", s)
        return [int(n) for n in nums]

    # Build lists (empty if that terminal is missing)
    t2_times = parse_interval(t2_raw) if t2_raw else []
    t3_times = parse_interval(t3_raw) if t3_raw else []

    # Fail if neither terminal has data
    if not t2_times and not t3_times:
        raise RuntimeError("No waiting-time data available for Terminal 2 or Terminal 3")

    # Compute average over whatever values we got
    all_times = t2_times + t3_times
    average = sum(all_times) / len(all_times)
    queue = int(round(average))

    # Use deliveryId timestamp if present, otherwise now
    timestamp = data.get("deliveryId") or datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")

    # Final reporting
    process_airport_result(queue, airport, healthcheck, timestamp)
    
# This function retrieves the waiting time at Arlanda airport
@_track("ARN")
def arlanda():
    # Define initial values
    healthcheck = os.environ.get("ARN_HEALTHCHECK") 
    airport = "ARN"
    airport_api = "https://www.swedavia.com/services/queuetimes/v2/airport/en/ARN/true"
    
    # Use requests module to send a GET request to the airport API and retrieve waiting time information as JSON
    response = requests.get(airport_api)
    waitingtime = json.loads(response.text)
    for queue_time in waitingtime['queueTimesList']:
        if queue_time['locationName'] == 'Terminal 5':
            timeinput = {queue_time["interval"]}
    
    # Loop through data in the waiting time JSON until you find the relevant security checkpoint waiting time
    numbers = list(map(int,re.findall('\d+', str(timeinput))))

    if isinstance(numbers[0], int):
        queue = numbers[0]
    else:
        print("Error: Could not get waitingtime for Arlanda.")
    
    process_airport_result(queue, airport, healthcheck)

# This function retrieves the waiting time at Dublin airport
@_track("DUB")
def dublin():
    # Define initial values
    healthcheck = os.environ.get("DUB_HEALTHCHECK")
    airport = "DUB"
    # Replaces /upi/SecurityTimes/GetTimes, which 404s since the site moved to a
    # Next.js front end backed by this API. Same {"T1": ..., "T2": ...} shape,
    # now with bare numeric strings ("12") rather than the old decorated ones.
    airport_api = "https://api.dublinairport.com/dap/get-security-times"

    # Use requests module to send a GET request to the airport API and retrieve waiting time information as JSON
    # raise_for_status so the next retirement surfaces as an HTTP error rather
    # than a JSON decode failure on an HTML error page, and a timeout so a hung
    # request cannot outlive the 5-minute schedule.
    response = requests.get(airport_api, timeout=10)
    response.raise_for_status()
    waitingtime = response.json()

    # Terminal 1 only, which is what this series has always been. The endpoint
    # also carries T2, but switching to a T1/T2 average would redefine the
    # target mid-series: every DUB row behind us is T1, and the forecaster
    # trains on that history. Publishing the terminals separately is a schema
    # change worth making deliberately, not a side effect of an endpoint swap.
    raw = waitingtime.get("T1")

    # Accept a bare integer, optionally prefixed by a comparator -- the old feed
    # decorated its values ("= 12"), so this one may start doing so again.
    # Anything else -- "Closed", "--", an empty string -- fails here on purpose:
    # it means "no reading", and the one thing we must not do is turn it into a
    # plausible number. The sign is part of the match rather than discarded,
    # because a negative is the pipeline's "closed / no reading" sentinel and
    # reading "-1" as 1 would be exactly such a plausible wrong number.
    match = re.fullmatch(r"\s*[=<>]?\s*(-?\d+)\s*", str(raw)) if raw is not None else None
    if match is None:
        raise RuntimeError(
            f"No usable Terminal 1 waiting time for Dublin Airport in {waitingtime!r}"
        )

    queue = int(match.group(1))
    if queue < 0:
        queue = 0

    process_airport_result(queue, airport, healthcheck)

@_track("EDI")
def edinburgh():
    # Environment variable for your Healthchecks ping URL
    healthcheck = os.environ.get("EDI_HEALTHCHECK")
    airport = "EDI"
    airport_api = "https://blip-api.edinburghairport.com/blip-api/blip?version=2"

    try:
        # Call the BLIP endpoint (keep a short timeout so your worker doesn’t hang)
        response = requests.get(airport_api, timeout=5)
        response.raise_for_status()            # raises on 4xx/5xx
        data = response.json()                 # → {'queue': 217, 'minutes': 4, ...}

        # Grab the “minutes” value – that’s the live wait-time indicator
        queue = data.get("minutes")
        if queue is None:
            print("Waiting time not found for Edinburgh Airport.")
            return

        # Normalise anything funky coming back from the API
        if queue < 0:
            queue = 0

    except (requests.RequestException, ValueError) as err:
        # Any network / JSON parsing issue ends up here
        print(f"Error retrieving wait time for Edinburgh Airport: {err}")
        return

    # Re-use your existing post-processing function
    process_airport_result(queue, airport, healthcheck)


# This function retrieves the waiting time at Oslo airport
@_track("OSL")
def oslo():
    # Define initial values
    healthcheck = os.environ.get("OSL_HEALTHCHECK") 
    airport = "OSL"
    airport_api = "https://avinor.no/Api/QueueTime/OSL"
    
    # Use requests module to send a GET request to the airport API and retrieve waiting time information as JSON
    response = requests.get(airport_api)
    waitingtime = json.loads(response.text)
    time_minutes_rounded = waitingtime.get("timeMinutesRounded")

    # If the first element of the extracted number list is an integer, assign its value to a queue variable. Otherwise print an error message
    if isinstance(time_minutes_rounded, int):
        queue = time_minutes_rounded
        if queue < 0:
            queue = 0
    else:
        print("Waiting time not found in the JSON data.")
    
    process_airport_result(queue, airport, healthcheck)


# # This function retrieves the waiting time at Berlin airport. Currently removed as BER has blocked the server.
# def berlin():
#     # Define initial values
#     healthcheck = os.environ.get("BER_HEALTHCHECK") 
#     airport = "BER"
#     airport_api = "https://ber.berlin-airport.de/api.aplsv2.json?lang=en"

#     # Use requests module to send a GET request to the airport API and retrieve waiting time information as JSON
#     response = requests.get(airport_api)
#     waitingtime = json.loads(response.text)
#     for i in waitingtime["data"]["apls-data"]:
#         if i["terminal"] == "T1" and i["security_control"] == "1":
#             low = i["low_minutes"]

#     for i in waitingtime["data"]["apls-data"]:
#             if i["terminal"] == "T1" and i["security_control"] == "1":
#                 high = i["high_minutes"]

#     time_minutes_rounded = high+low
#     time_minutes_rounded = time_minutes_rounded / 2
#     time_minutes_rounded = int(round(time_minutes_rounded, 1))

#     # If the first element of the extracted number list is an integer, assign its value to a queue variable. Otherwise print an error message
#     if type(time_minutes_rounded) == int:
#         queue = time_minutes_rounded
#     else:
#         print("Waiting time not found in the JSON data.")    
#     # Get current UTC datetime and format as string
#     now_utc = datetime.utcnow()
#     timestamp = now_utc.strftime('%Y-%m-%dT%H:%M:%S')
    
#     # Call three other functions to write the retrieved waiting time data to a database, firebase, and to perform a healthcheck. Store the result of each function into corresponding variables
#     database_write_status = database_write(queue, timestamp, airport)
#     firebase_write_status = firebase_write(airport)
#     supabase_write_status = supabase_write(queue, timestamp, airport)
#     healthcheck_perform_status = healthcheck_perform(healthcheck)
    
#     # Print a completion message with the status results from the three previous function calls
#     print("Airport "+str(airport)+" was completed with the following status. Database: "+str(database_write_status)+". Firebase: "+str(firebase_write_status)+". Healthcheck: "+str(healthcheck_perform_status)+". Queue is "+str(queue)+" at "+str(timestamp))

