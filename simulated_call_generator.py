import pandas as pd
import random
from datetime import datetime, timedelta
from collections import defaultdict

# Configuration des paramètres
fraud_types = ['SIM Box', 'Wangiri', 'Night Call', 'Short Calls', 'Shared IMEI', 'SIM Clonning', None]
country_info = {
    "+216": {"mcc": "603", "mnc_range": (1, 3)},   # Tunisie
    "+33": {"mcc": "208", "mnc_range": (10, 29)},  # France
    "+49": {"mcc": "262", "mnc_range": (1, 5)},    # Allemagne
    "+1": {"mcc": "310", "mnc_range": (1, 99)},    # USA
    "+44": {"mcc": "234", "mnc_range": (1, 50)},   # UK
    "+34": {"mcc": "214", "mnc_range": (1, 5)},    # Espagne
    "+91": {"mcc": "404", "mnc_range": (1, 70)},   # Inde
    "+81": {"mcc": "440", "mnc_range": (1, 99)},   # Japon
}

# Structures pour gérer les IMEI partagés
shared_imei_pool = defaultdict(list)
current_shared_imeis = []
imei_imsi_coverage = defaultdict(set)

def generate_random_phone(prefix="+216"):
    return prefix + str(random.randint(10000000, 99999999))

def get_mcc_mnc_for_number(number):
    for prefix, info in country_info.items():
        if number.startswith(prefix):
            mcc = info["mcc"]
            mnc = str(random.randint(*info["mnc_range"]))
            return mcc, mnc
    return "999", "99"

def get_foreign_mcc_mnc():
    foreign_countries = [info for prefix, info in country_info.items() if info["mcc"] != "603"]
    country = random.choice(foreign_countries)
    return country["mcc"], str(random.randint(*country["mnc_range"]))

def setup_shared_imei_cases():
    global current_shared_imeis
    num_shared_devices = random.randint(5, 10)
    
    for _ in range(num_shared_devices):
        imei = str(random.randint(100000000000000, 999999999999999))
        num_imsis = random.randint(3, 10)
        
        for _ in range(num_imsis):
            mcc, mnc = "603", str(random.randint(1, 3)).zfill(2)
            imsi = mcc + mnc + str(random.randint(1000000000, 9999999999))
            shared_imei_pool[imei].append(imsi)
        
        current_shared_imeis.append(imei)

def get_shared_imei_case():
    if not current_shared_imeis:
        setup_shared_imei_cases()
    
    imei = random.choice(current_shared_imeis)
    imsi = random.choice(shared_imei_pool[imei])
    
    imei_imsi_coverage[imei].add(imsi)
    
    return imei, imsi

def ensure_imei_coverage(df):
    shared_imei_df = df[df['fraud_type'] == 'Shared IMEI']
    
    for imei in shared_imei_df['IMEI'].unique():
        unique_imsis = set(shared_imei_df[shared_imei_df['IMEI'] == imei]['IMSI'])
        
        if len(unique_imsis) < 2:
            available_imsis = [imsi for imsi in shared_imei_pool[imei] if imsi not in unique_imsis]
            
            if available_imsis:
                new_imsi = random.choice(available_imsis)
                new_row = create_shared_imei_record(imei, new_imsi)
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    
    return df.sample(frac=1).reset_index(drop=True)

def create_shared_imei_record(imei, imsi):
    now = datetime.now()
    call_start = now - timedelta(days=random.randint(0, 30))
    duration = random.randint(30, 300)
    call_end = call_start + timedelta(seconds=duration)
    
    return {
        "Origination Date & Time": call_start,
        "Disconnect Date & Time": call_end,
        "Calling Party ID (A Number)": generate_random_phone("+216"),
        "Called Party ID (B Number)": generate_random_phone("+216"),
        "Call Duration (s)": duration,
        "Release Cause": 34,
        "Type of Call": "National",
        "IMSI": imsi,
        "IMEI": imei,
        "MCC": "603",
        "MNC": str(random.randint(1, 3)).zfill(2),
        "LAC": random.randint(1000, 9999),
        "is_fraud": True,
        "fraud_type": "Shared IMEI"
    }

def generate_sim_clonning_pair():
    now = datetime.now()
    call_time = now - timedelta(days=random.randint(0, 30))
    
    duration = random.randint(10, 180)
    caller = generate_random_phone("+216")
    callee = generate_random_phone("+216")
    mcc, mnc = "603", str(random.randint(1, 3)).zfill(2)
    imsi = mcc + mnc + str(random.randint(1000000000, 9999999999))
    imei = str(random.randint(100000000000000, 999999999999999))
    
    lac1 = random.randint(1000, 9999)
    time1 = call_time.replace(second=random.randint(0, 59))
    end_time1 = time1 + timedelta(seconds=duration)
    
    fraud_call = {
        "Origination Date & Time": time1,
        "Disconnect Date & Time": end_time1,
        "Calling Party ID (A Number)": caller,
        "Called Party ID (B Number)": callee,
        "Call Duration (s)": duration,
        "Release Cause": 34,
        "Type of Call": "National",
        "IMSI": imsi,
        "IMEI": imei,
        "MCC": mcc,
        "MNC": mnc,
        "LAC": lac1,
        "is_fraud": True,
        "fraud_type": "SIM Clonning"
    }
    
    time2 = time1 + timedelta(minutes=2)
    end_time2 = time2 + timedelta(seconds=duration)
    lac2 = lac1 + random.choice([-100, -50, 50, 100])
    lac2 = max(1000, min(9999, lac2))
    
    fraud_call1 = {
        "Origination Date & Time": time2,
        "Disconnect Date & Time": end_time2,
        "Calling Party ID (A Number)": caller,
        "Called Party ID (B Number)": callee,
        "Call Duration (s)": duration,
        "Release Cause": 34,
        "Type of Call": "National",
        "IMSI": imsi,
        "IMEI": imei,
        "MCC": mcc,
        "MNC": mnc,
        "LAC": lac2,
        "is_fraud": True,
        "fraud_type": "SIM Clonning"
    }
    
    return [fraud_call, fraud_call1]

def generate_short_calls_sequence():
    now = datetime.now()
    base_time = now - timedelta(days=random.randint(0, 30))
    num_calls = random.randint(5, 10)
    calls = []
    
    caller = generate_random_phone("+216")
    mcc, mnc = "603", str(random.randint(1, 3)).zfill(2)
    imsi = mcc + mnc + str(random.randint(1000000000, 9999999999))
    imei = str(random.randint(100000000000000, 999999999999999))
    lac = random.randint(1000, 9999)
    
    called_numbers = [generate_random_phone("+216") for _ in range(num_calls)]
    time_offset = 0
    
    for i in range(num_calls):
        call_time = base_time + timedelta(seconds=time_offset)
        duration = random.randint(1, 5)
        end_time = call_time + timedelta(seconds=duration)
        
        calls.append({
            "Origination Date & Time": call_time,
            "Disconnect Date & Time": end_time,
            "Calling Party ID (A Number)": caller,
            "Called Party ID (B Number)": called_numbers[i],
            "Call Duration (s)": duration,
            "Release Cause": 34,
            "Type of Call": "National",
            "IMSI": imsi,
            "IMEI": imei,
            "MCC": mcc,
            "MNC": mnc,
            "LAC": lac,
            "is_fraud": True,
            "fraud_type": "Short Calls"
        })
        
        time_offset += random.randint(1, 30)
    
    return calls

def generate_wangiri_sequence():
    now = datetime.now()
    base_time = now - timedelta(days=random.randint(0, 30))
    num_calls = random.randint(4, 8)
    calls = []
    
    caller_prefix = random.choice([p for p in country_info if p != "+216"])
    caller = generate_random_phone(caller_prefix)
    mcc, mnc = get_mcc_mnc_for_number(caller)
    
    called_numbers = [generate_random_phone("+216") for _ in range(num_calls)]
    time_offset = 0
    
    for i in range(num_calls):
        call_time = base_time + timedelta(seconds=time_offset)
        
        calls.append({
            "Origination Date & Time": call_time,
            "Disconnect Date & Time": call_time,
            "Calling Party ID (A Number)": caller,
            "Called Party ID (B Number)": called_numbers[i],
            "Call Duration (s)": 0,
            "Release Cause": 34,
            "Type of Call": "International",
            "IMSI": mcc + mnc.zfill(2) + str(random.randint(1000000000, 9999999999)),
            "IMEI": str(random.randint(100000000000000, 999999999999999)),
            "MCC": mcc,
            "MNC": mnc.zfill(2),
            "LAC": random.randint(1000, 9999),
            "is_fraud": True,
            "fraud_type": "Wangiri"
        })
        
        time_offset += random.randint(1, 10)
    
    return calls

def generate_cdr_row(fraud_type=None):
    try:
        if fraud_type == 'SIM Clonning':
            return None
            
        now = datetime.now()
        call_start = now - timedelta(days=random.randint(0, 30))
        duration = random.randint(1, 300)
        caller = generate_random_phone("+216")
        callee = generate_random_phone("+216")
        call_type = "National"
        mcc, mnc = get_mcc_mnc_for_number(caller)
        release_cause = random.choice([16, 17, 31, 34, 41])
        imsi = mcc + mnc.zfill(2) + str(random.randint(1000000000, 9999999999))
        imei = str(random.randint(100000000000000, 999999999999999))
        is_fraud = fraud_type is not None
        
        if fraud_type == 'Night Call':
            hour = random.randint(1, 4)
            call_start = call_start.replace(hour=hour, minute=random.randint(0, 59), second=random.randint(0, 59))
            duration = random.randint(1, 30)
            call_type = random.choice(["National", "International"])
            
            if call_type == "International":
                caller = random.choice([generate_random_phone(p) for p in country_info if p != "+216"])
                callee = random.choice([generate_random_phone("+216"), generate_random_phone(random.choice(list(country_info.keys())))])
            
            mcc, mnc = get_mcc_mnc_for_number(caller)
            release_cause = 34
            
        elif fraud_type == 'SIM Box':
            duration = random.randint(3, 15)
            mcc, mnc = get_foreign_mcc_mnc()
            release_cause = 34
            
        elif fraud_type == 'Wangiri':
            duration = 0
            release_cause = 34
            
        elif fraud_type == 'Short Calls':
            duration = random.randint(1, 5)
            release_cause = 34
            
        elif fraud_type == 'Shared IMEI':
            duration = random.randint(30, 300)
            imei, imsi = get_shared_imei_case()
            release_cause = 34
            
        call_end = call_start + timedelta(seconds=duration)
        
        return {
            "Origination Date & Time": call_start,
            "Disconnect Date & Time": call_end,
            "Calling Party ID (A Number)": caller,
            "Called Party ID (B Number)": callee,
            "Call Duration (s)": duration,
            "Release Cause": release_cause,
            "Type of Call": call_type,
            "IMSI": imsi,
            "IMEI": imei,
            "MCC": mcc,
            "MNC": mnc.zfill(2),
            "LAC": random.randint(1000, 9999),
            "is_fraud": is_fraud,
            "fraud_type": fraud_type if is_fraud else None
        }
        
    except Exception as e:
        return None

def robust_sort_dataframe(df):
    df['Origination Date & Time'] = pd.to_datetime(df['Origination Date & Time'], errors='coerce')
    df = df.dropna(subset=['Origination Date & Time'])
    df = df.sort_values('Origination Date & Time', ascending=True, kind='mergesort')
    return df.reset_index(drop=True)

def generate_cdr_dataset(n_normal=50000, n_fraud=100000):
    setup_shared_imei_cases()
    other_rows = []
    normal_count = 0
    
    while normal_count < n_normal:
        row = generate_cdr_row()
        if row and not row['is_fraud']:
            other_rows.append(row)
            normal_count += 1
    
    fraud_distribution = {
        'SIM Box': 0.25,
        'Wangiri': 0.20,
        'Night Call': 0.15,
        'Short Calls': 0.15,
        'Shared IMEI': 0.15
    }
    
    fraud_counts = {ftype: int(n_fraud * percentage) for ftype, percentage in fraud_distribution.items()}
    
    wangiri_sequences = []
    num_wangiri_sequences = max(1, fraud_counts['Wangiri'] // 4)
    for _ in range(num_wangiri_sequences):
        seq = generate_wangiri_sequence()
        wangiri_sequences.extend(seq)
    
    remaining_wangiri = fraud_counts['Wangiri'] - len(wangiri_sequences)
    for _ in range(remaining_wangiri):
        row = generate_cdr_row(fraud_type='Wangiri')
        if row and row['is_fraud'] and row['fraud_type'] == 'Wangiri':
            wangiri_sequences.append(row)
    
    short_calls_sequences = []
    num_short_calls_sequences = max(1, fraud_counts['Short Calls'] // 5)
    for _ in range(num_short_calls_sequences):
        seq = generate_short_calls_sequence()
        short_calls_sequences.extend(seq)
    
    remaining_short_calls = fraud_counts['Short Calls'] - len(short_calls_sequences)
    for _ in range(remaining_short_calls):
        row = generate_cdr_row(fraud_type='Short Calls')
        if row and row['is_fraud'] and row['fraud_type'] == 'Short Calls':
            short_calls_sequences.append(row)
    
    for fraud_type, count in fraud_counts.items():
        if fraud_type in ['Wangiri', 'Short Calls']:
            continue
            
        generated = 0
        while generated < count:
            row = generate_cdr_row(fraud_type=fraud_type)
            if row and row['is_fraud'] and row['fraud_type'] == fraud_type:
                other_rows.append(row)
                generated += 1
    
    sim_clonning_rows = []
    num_sim_clonning = int(n_fraud * 0.10)
    
    for _ in range(num_sim_clonning):
        pair = generate_sim_clonning_pair()
        sim_clonning_rows.extend(pair)
    
    all_rows = other_rows + wangiri_sequences + short_calls_sequences + sim_clonning_rows
    
    df = pd.DataFrame(all_rows)
    df = robust_sort_dataframe(df)
    df = ensure_imei_coverage(df)
    
    output_file = "cdr_dataset_final.csv"
    df.to_csv(output_file, index=False, date_format='%Y-%m-%d %H:%M:%S')
    
    print(f"Nombre total de lignes générées: {len(df)}")
    
    return df

if __name__ == "__main__":
    generate_cdr_dataset()
    


    