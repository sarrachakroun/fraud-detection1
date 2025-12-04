import pandas as pd
import random
from datetime import datetime, timedelta
import numpy as np
from faker import Faker

# Initialize Faker for realistic names/locations
fake = Faker()

# Enhanced Configuration
TOTAL_RECORDS = 90000
FRAUD_RATIO = 0.50  # Reduced from 5% to 3% (more realistic)
AMBIGUOUS_RATIO = 0.50  # Records that could be either fraud or normal

# Enhanced fraud types with more subtle patterns
fraud_types = {
    'SIMBox': {'weight': 0.10, 'call_volume': (20, 40), 'duration_range': (30, 180)},  # appels plus longs, nombreux
    'Wangiri': {'weight': 0.15, 'call_volume': (5, 15), 'duration_range': (0, 2)},    # appels très courts
    'ShortCalls': {'weight': 0.10, 'call_volume': (8, 20), 'duration_range': (1, 20)},# appels courts
    'NightCall': {'weight': 0.05, 'call_volume': (3, 8), 'hour_range': (1, 5)},      # appels nocturnes
    'SharedIMEI': {'weight': 0.05, 'device_count': (2, 5)},                           # même IMEI plusieurs IMSI
    'SIMCloning': {'weight': 0.05, 'call_volume': (2, 5)},                             # même IMSI, plusieurs appels
    None: {'weight': 1 - 0.50}                                                       # Normal
}


# Enhanced country information with operator names
country_info = {
    "+216": {"mcc": "603", "mnc_range": (1, 3), "operators": ["Ooredoo", "Orange", "Tunisie Telecom"]},
    "+33": {"mcc": "208", "mnc_range": (10, 29), "operators": ["Orange", "SFR", "Free"]},
    "+49": {"mcc": "262", "mnc_range": (1, 5), "operators": ["Telecom", "Vodafone", "O2"]},
    "+1": {"mcc": "310", "mnc_range": (1, 99), "operators": ["Verizon", "AT&T", "T-Mobile"]}
}

intl_prefixes = list(country_info.keys())

def generate_random_phone(prefix="+216"):
    if prefix == "+216":
        first_digit = random.choice(['2', '4', '5', '9'])
        return prefix + first_digit + str(random.randint(1000000, 9999999))
    else:
        return prefix + str(random.randint(10000000, 99999999))

def get_mcc_mnc_for_number(number):
    for prefix, info in country_info.items():
        if number.startswith(prefix):
            mcc = info["mcc"]
            mnc = str(random.randint(*info["mnc_range"])).zfill(2)
            return mcc, mnc
    return "999", "99"

def add_realistic_noise(df):
    """Introduce realistic data quality issues"""
    for col in ['imei', 'lac', 'cell_id', 'call_type']:
        df.loc[df.sample(frac=random.uniform(0.01, 0.05)).index, col] = None
    
    df['caller_number'] = df['caller_number'].apply(
        lambda x: x.replace('+', '00') if random.random() < 0.1 else x
    )
    
    time_shift_indices = df.sample(frac=0.01).index
    df.loc[time_shift_indices, 'timestamp'] = pd.to_datetime(
        df.loc[time_shift_indices, 'timestamp']
    ) + pd.to_timedelta(np.random.randint(-24, 24), unit='h')
    
    return df

def generate_ambiguous_records(df, ratio=AMBIGUOUS_RATIO):
    """Create records that could be either fraud or normal"""
    ambiguous_idx = df[df['is_fraud'] == False].sample(frac=ratio).index
    
    df.loc[ambiguous_idx, 'call_duration'] = df.loc[ambiguous_idx, 'call_duration'].apply(
        lambda x: min(x, random.randint(5, 20))
    )
    
    wangiri_idx = ambiguous_idx[:len(ambiguous_idx)//3]
    df.loc[wangiri_idx, 'call_duration'] = df.loc[wangiri_idx, 'call_duration'].apply(
        lambda x: random.randint(1, 3) if random.random() < 0.3 else x
    )
    
    return df

def enhance_fraud_patterns(df):
    """Make fraud patterns less obvious"""
    for fraud_type in fraud_types:
        if fraud_type is None:
            continue
        fraud_idx = df[df['fraud_type'] == fraud_type].index
        if len(fraud_idx) > 10:
            noise_idx = np.random.choice(
                fraud_idx, 
                size=int(len(fraud_idx)*random.uniform(0.1, 0.2)), 
                replace=False
            )
            df.loc[noise_idx, 'call_duration'] = df.loc[noise_idx, 'call_duration'].apply(
                lambda x: x + random.randint(10, 60)
            )
            df.loc[noise_idx, 'release_cause'] = 16
    return df

def generate_cdr_row(fraud_type=None, forced_values=None):
    """Enhanced row generator with realistic variations"""
    if forced_values and 'timestamp' in forced_values:
        call_start = datetime.strptime(forced_values['timestamp'], "%Y-%m-%d %H:%M:%S")
    else:
        now = datetime.now()
        call_start = now - timedelta(
            days=random.randint(0, 180),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
            seconds=random.randint(0, 59)
        )

    duration = random.randint(10, 600)
    call_type = random.choice(['Local', 'National', 'International'])
    release_cause = random.choice([16, 17, 31, 34, 41])
    
    if fraud_type == 'SIMBox':
        duration = random.randint(3, 25)
        call_type = 'Local'
        if random.random() < 0.15:
            duration = random.randint(10, 30)
            release_cause = 16
        else:
            release_cause = random.choice([16, 34, 41])
    elif fraud_type == 'Wangiri':
        if random.random() < 0.05:
            duration = random.randint(1, 3)
            release_cause = 16
        else:
            duration = 0
            release_cause = 34
    elif fraud_type == 'ShortCalls':
        duration = random.randint(1, 8)
        call_type = 'Local'
        release_cause = 17
    elif fraud_type == 'NightCall':
        call_start = call_start.replace(hour=random.randint(1, 5), minute=random.randint(0, 59))
        call_type = random.choice(['Local', 'National'])
    elif fraud_type in ['SharedIMEI', 'SIMCloning']:
        pass

    call_end = call_start + timedelta(seconds=duration)
    
    if call_type == 'International':
        caller = generate_random_phone(random.choice(intl_prefixes))
        callee = generate_random_phone("+216")
    else:
        caller = generate_random_phone("+216")
        callee = generate_random_phone("+216")
    
    # MODIF: Use forced MCC if provided, else determine from number
    if forced_values and 'mcc' in forced_values:
        mcc = forced_values['mcc']  # MODIF
        mnc = forced_values.get('mnc', str(random.randint(1, 99)).zfill(2))  # MODIF
    else:
        mcc, mnc = get_mcc_mnc_for_number(caller)  # MODIF
    
    msin = str(random.randint(1000000000, 9999999999))
    imsi = mcc + mnc + msin
    
    if fraud_type == 'SIMCloning':
        imsi = "60301" + str(random.randint(100000, 999999))
        mcc = random.choice(["603", "310", "404"])
    
    if fraud_type == 'SharedIMEI':
        imei = "35600000" + str(random.randint(10000000, 99999999))
    else:
        imei = str(random.randint(100000000000000, 999999999999999))
    
    lac = random.randint(1000, 9999)
    cell_id = random.randint(10000, 99999)
    
    row = {
        "timestamp": call_start.strftime("%Y-%m-%d %H:%M:%S"),
        "call_end_time": call_end.strftime("%Y-%m-%d %H:%M:%S"),
        "call_duration": duration,
        "caller_number": caller,
        "callee_number": callee,
        "call_type": call_type,
        "release_cause": release_cause,
        "imsi": imsi,
        "imei": imei,
        "mcc": mcc,
        "mnc": mnc,
        "lac": lac,
        "cell_id": cell_id,
        "is_fraud": fraud_type is not None,
        "fraud_type": fraud_type or "None",
        "operator": random.choice(country_info.get(caller[:3], {}).get("operators", ["Unknown"])),
        "device_model": fake.random_element(elements=(
            "iPhone 12", "Samsung Galaxy S20", "Huawei P40", 
            "Xiaomi Redmi Note", "Nokia 3310"
        )),
        "roaming": random.random() < 0.05
    }
    
    if random.random() < 0.1 and not fraud_type:
        row.update({
            "call_duration": random.choice([0, 600]),
            "release_cause": random.choice([31, 34])
        })
    
    if forced_values:
        row.update(forced_values)
    return row

def generate_cdr_dataset(total_records=TOTAL_RECORDS, fraud_ratio=FRAUD_RATIO):
    rows = []
    fraud_count = int(total_records * fraud_ratio)
    normal_count = total_records - fraud_count
    
    for _ in range(normal_count):
        rows.append(generate_cdr_row())
    
    fraud_types_dist = [k for k in fraud_types.keys() if k is not None]
    fraud_weights = [fraud_types[k]['weight'] for k in fraud_types_dist]
    fraud_weights = [w/sum(fraud_weights) for w in fraud_weights]
    
    fraud_blocks = []
    
    for _ in range(fraud_count):
        fraud_type = np.random.choice(fraud_types_dist, p=fraud_weights)
        
        if fraud_type == 'SIMBox':
            # MODIF: MCC différent de 603
            mcc_list = ["602", "604", "605", "606", "607"]
            simbox_mcc = random.choice(mcc_list)
            
            simbox_imsi = simbox_mcc + "01" + str(random.randint(1000000000, 9999999999))
            simbox_imei = "35600000" + str(random.randint(10000000, 99999999))
            call_count = random.randint(*fraud_types['SIMBox']['call_volume'])

            foreign_prefix = random.choice([p for p in intl_prefixes if p != "+216"])
            foreign_numbers = [generate_random_phone(foreign_prefix) for _ in range(5)]

            lac = random.randint(1000, 9999)
            cell_id = random.randint(10000, 99999)

            block = []
            base_time = datetime.now() - timedelta(days=random.randint(0, 180))

            for i in range(call_count):
                call_time = base_time + timedelta(minutes=random.randint(0, 59), seconds=random.randint(0, 59))
                row = generate_cdr_row('SIMBox', {
                    "imsi": simbox_imsi,
                    "imei": simbox_imei,
                    "call_type": random.choice(["Local", "National"]),  # MODIF: either type
                    "callee_number": generate_random_phone("+216"),
                    "caller_number": random.choice(foreign_numbers),
                    "call_duration": random.randint(3, 25),
                    "release_cause": random.choice([16, 34, 41]),
                    "lac": lac,
                    "cell_id": cell_id,
                    "timestamp": call_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "mcc": simbox_mcc  # MODIF: force MCC != 603
                })
                block.append(row)
            fraud_blocks.append(block)
        elif fraud_type == 'Wangiri':
            wangiri_caller = generate_random_phone(random.choice([p for p in intl_prefixes if p != "+216"]))
            call_count = random.randint(*fraud_types['Wangiri']['call_volume'])
            base_time = datetime.now() - timedelta(days=random.randint(0, 180))
            block = []
            
            for i in range(call_count):
                call_time = base_time + timedelta(seconds=i*random.uniform(1, 2))
                row = generate_cdr_row('Wangiri', {
                    "caller_number": wangiri_caller,
                    "callee_number": generate_random_phone("+216"),
                    "call_duration": 0 if random.random() > 0.05 else random.randint(1, 3),
                    "timestamp": call_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "call_end_time": call_time.strftime("%Y-%m-%d %H:%M:%S")
                })
                block.append(row)
            fraud_blocks.append(block)
        
        elif fraud_type == 'ShortCalls':
            short_caller = generate_random_phone("+216")
            call_count = random.randint(*fraud_types['ShortCalls']['call_volume'])
            base_time = datetime.now() - timedelta(days=random.randint(0, 180))
            block = []
            
            for i in range(call_count):
                call_time = base_time + timedelta(seconds=i*random.uniform(1, 2))
                duration = random.randint(1, 8)
                row = generate_cdr_row('ShortCalls', {
                    "caller_number": short_caller,
                    "callee_number": generate_random_phone("+216"),
                    "call_duration": duration,
                    "timestamp": call_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "call_end_time": (call_time + timedelta(seconds=duration)).strftime("%Y-%m-%d %H:%M:%S")
                })
                block.append(row)
            fraud_blocks.append(block)
        
        elif fraud_type == 'NightCall':
            night_caller = generate_random_phone("+216")
            call_count = random.randint(*fraud_types['NightCall']['call_volume'])
            block = []
            for _ in range(call_count):
                row = generate_cdr_row('NightCall', {
                    "caller_number": night_caller,
                    "callee_number": generate_random_phone("+216"),
                    "timestamp": (datetime.now() - timedelta(days=random.randint(0, 180))
                                ).replace(hour=random.randint(1, 5), minute=random.randint(0, 59))
                                .strftime("%Y-%m-%d %H:%M:%S")
                })
                block.append(row)
            fraud_blocks.append(block)
        
        elif fraud_type == 'SharedIMEI':
            shared_imei = "35600000" + str(random.randint(10000000, 99999999))
            imsi_count = random.randint(*fraud_types['SharedIMEI']['device_count'])
            block = []
            for _ in range(imsi_count):
                row = generate_cdr_row('SharedIMEI', {
                    "imei": shared_imei,
                    "imsi": "603" + str(random.randint(10, 30)).zfill(2) + str(random.randint(1000000000, 9999999999))
                })
                block.append(row)
            fraud_blocks.append(block)
        
        elif fraud_type == 'SIMCloning':
             cloned_imsi = "60301" + str(random.randint(100000,999999))  # IMSI fixe pour ce bloc
             call_count = random.randint(*fraud_types['SIMCloning']['call_volume'])
             base_time = datetime.now() - timedelta(days=random.randint(0,180))
             block = []
             for _ in range(call_count):
                caller = generate_random_phone("+216")  # différents caller_number
                callee = generate_random_phone("+216")
                mcc = random.choice(["603","310","404"])
                mnc = str(random.randint(1,99)).zfill(2)
                timestamp = (base_time + timedelta(seconds=random.randint(0,300))).strftime("%Y-%m-%d %H:%M:%S")
                row = generate_cdr_row('SIMCloning',{
                    "caller_number": caller,
                    "callee_number": callee,
                    "imsi": cloned_imsi,  # MODIF SIMCLONING
                    "mcc": mcc,
                    "mnc": mnc,
                    "timestamp": timestamp,
                    "call_end_time": (datetime.strptime(timestamp,"%Y-%m-%d %H:%M:%S")+timedelta(seconds=random.randint(10,300))).strftime("%Y-%m-%d %H:%M:%S")
                })
                block.append(row)
             fraud_blocks.append(block)
    
    # Insert fraud blocks
    for block in fraud_blocks:
        insert_pos = random.randint(0, len(rows))
        rows[insert_pos:insert_pos] = block
    
    df = pd.DataFrame(rows)
    
    # Post-processing enhancements
    df = add_realistic_noise(df)
    df = generate_ambiguous_records(df)
    df = enhance_fraud_patterns(df)
    
    # Add derived features
    df['call_hour'] = pd.to_datetime(df['timestamp']).dt.hour
    df['call_weekday'] = pd.to_datetime(df['timestamp']).dt.weekday
    
    # Simulate some incorrect fraud labels (5% of fraud cases mislabeled)
    fraud_idx = df[df['is_fraud']].index
    mislabel_idx = np.random.choice(
        fraud_idx, 
        size=int(len(fraud_idx)*0.05), 
        replace=False
    )
    df.loc[mislabel_idx, 'is_fraud'] = False
    df.loc[mislabel_idx, 'fraud_type'] = "None"
    
    return df

# Generate and save dataset
print("Generating enhanced CDR fraud dataset...")
df = generate_cdr_dataset()
print(f"Dataset generated with {len(df)} records ({df['is_fraud'].mean():.1%} fraud)")

# Save in chunks
chunk_size = 10000
for i, chunk in enumerate(np.array_split(df, len(df) // chunk_size)):
    chunk.to_csv(f"realistic_cdr_fraud_dataset_part_{i+1}.csv", index=False)
    print(f"Saved part {i+1} with {len(chunk)} records")

print("✅ Dataset generation complete with enhanced fraud patterns!")     