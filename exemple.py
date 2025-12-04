import pandas as pd
import random
from datetime import datetime, timedelta
import numpy as np
from faker import Faker

fake = Faker()

TOTAL_RECORDS = 200
FRAUD_RATIO = 0.1

fraud_types = {
    'SIMBox': {'weight': 0.25, 'call_volume': (5, 10)},
    'Wangiri': {'weight': 0.30, 'call_volume': (3, 6)},
    'ShortCalls': {'weight': 0.25, 'call_volume': (4, 8)},
    'NightCall': {'weight': 0.05, 'call_volume': (2, 4)},
    'SharedIMEI': {'weight': 0.10, 'device_count': (2, 3)},
    'SIMCloning': {'weight': 0.10, 'call_volume': (2, 3)},
    None: {'weight': 1 - FRAUD_RATIO}
}

country_info = {
    "+216": {"mcc": "603", "mnc_range": (1, 3), "operators": ["Ooredoo","Orange","Tunisie Telecom"]},
    "+33": {"mcc": "208", "mnc_range": (10, 29), "operators": ["Orange","SFR","Free"]},
    "+49": {"mcc": "262", "mnc_range": (1, 5), "operators": ["Telecom","Vodafone","O2"]},
    "+1": {"mcc": "310", "mnc_range": (1, 99), "operators": ["Verizon","AT&T","T-Mobile"]}
}

intl_prefixes = list(country_info.keys())

def generate_random_phone(prefix="+216"):
    if prefix=="+216": return prefix + random.choice(['2','4','5','9']) + str(random.randint(1000000,9999999))
    return prefix + str(random.randint(10000000,99999999))

def get_mcc_mnc(number):
    for p, info in country_info.items():
        if number.startswith(p):
            return info["mcc"], str(random.randint(*info["mnc_range"])).zfill(2)
    return "999","99"

def generate_cdr_row(caller=None, fraud_type=None, imsi_val=None, imei_val=None, start_time=None):
    now = datetime.now()
    call_start = start_time if start_time else now - timedelta(days=random.randint(0,180),
                                                             hours=random.randint(0,23),
                                                             minutes=random.randint(0,59),
                                                             seconds=random.randint(0,59))
    duration = random.randint(10,600)
    call_type = random.choice(['Local','National','International'])
    release_cause = random.choice([16,17,31,34,41])
    
    # MODIFICATION SIMBOX : MCC != 603 et call_type Local/National
    if fraud_type=='SIMBox':
        duration=random.randint(3,25)
        call_type=random.choice(['Local','National'])  # MODIFICATION
        release_cause=random.choice([16,34,41])
    
    elif fraud_type=='Wangiri': duration=0; release_cause=34
    elif fraud_type=='ShortCalls': duration=random.randint(1,8); call_type='Local'; release_cause=17
    elif fraud_type=='NightCall': call_start=call_start.replace(hour=random.randint(1,5),minute=random.randint(0,59)); call_type=random.choice(['Local','National'])
    
    call_end = call_start + timedelta(seconds=duration)
    caller = caller if caller else generate_random_phone(random.choice(intl_prefixes if call_type=="International" else ["+216"]))
    callee = generate_random_phone("+216")
    
    # MODIFICATION SIMBOX : MCC différent de 603
    if fraud_type=='SIMBox':
        mcc = random.choice([c for c in ["208","262","310","404"] if c!="603"])  # MODIFICATION
    else:
        mcc, _ = get_mcc_mnc(caller)
        
    mnc = str(random.randint(1,99)).zfill(2)
    imsi = imsi_val if imsi_val else mcc + mnc + str(random.randint(1000000000,9999999999))
    imei = imei_val if imei_val else (str(random.randint(100000000000000,999999999999999)) if fraud_type!='SharedIMEI' else "35600000"+str(random.randint(10000000,99999999)))
    lac = random.randint(1000,9999)
    cell_id = random.randint(10000,99999)
    
    return {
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
        "operator": random.choice(country_info.get(caller[:3],{}).get("operators",["Unknown"])),
        "device_model": fake.random_element(["iPhone 12","Samsung Galaxy S20","Huawei P40","Xiaomi Redmi Note","Nokia 3310"]),
        "roaming": random.random()<0.05
    }

def generate_cdr_dataset(total_records=TOTAL_RECORDS, fraud_ratio=FRAUD_RATIO):
    rows=[]
    fraud_count = int(total_records*fraud_ratio)
    normal_count = total_records - fraud_count
    
    # Générer normales
    for _ in range(normal_count):
        rows.append(generate_cdr_row())
    
    # Générer fraudes en blocs
    fraud_types_dist=[k for k in fraud_types.keys() if k is not None]
    fraud_weights=[fraud_types[k]['weight'] for k in fraud_types_dist]
    fraud_weights=[w/sum(fraud_weights) for w in fraud_weights]
    
    for _ in range(fraud_count):
        ftype = np.random.choice(fraud_types_dist,p=fraud_weights)
        
        if ftype in ['Wangiri','ShortCalls']:
            caller = generate_random_phone("+216")
            call_count = random.randint(*fraud_types[ftype]['call_volume'])
            base_time = datetime.now() - timedelta(days=random.randint(0,180))
            for i in range(call_count):
                rows.append(generate_cdr_row(caller=caller, fraud_type=ftype, start_time=base_time + timedelta(seconds=i)))
        
        elif ftype=='SIMCloning':
            imsi_val = "60301"+str(random.randint(100000,999999))
            call_count = random.randint(*fraud_types['SIMCloning']['call_volume'])
            base_time = datetime.now() - timedelta(days=random.randint(0,180))
            for i in range(call_count):
                rows.append(generate_cdr_row(fraud_type=ftype, imsi_val=imsi_val, start_time=base_time + timedelta(seconds=i*random.randint(1,10))))
        
        elif ftype=='SharedIMEI':
            imei_val = "35600000"+str(random.randint(10000000,99999999))
            device_count = random.randint(*fraud_types['SharedIMEI']['device_count'])
            for _ in range(device_count):
                rows.append(generate_cdr_row(fraud_type=ftype, imei_val=imei_val))
        
        else:
            rows.append(generate_cdr_row(fraud_type=ftype))
    
    df=pd.DataFrame(rows)
    df['call_hour']=pd.to_datetime(df['timestamp']).dt.hour
    df['call_weekday']=pd.to_datetime(df['timestamp']).dt.weekday
    return df

# Générer dataset
df = generate_cdr_dataset()
df.to_csv("cdr_200_with_labels.csv", index=False)
df.drop(columns=['is_fraud','fraud_type']).to_csv("cdr_200_without_labels.csv", index=False)
print("✅ Files generated: cdr_200_with_labels.csv & cdr_200_without_labels.csv")       