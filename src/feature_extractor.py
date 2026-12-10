import numpy as np
import pandas as pd
import re
import math
import base64
from scapy.all import rdpcap, IP, TCP, UDP, ICMP


# Feature columns in the exact order used by the scaler during training
FEATURE_COLUMNS = [
    'Protocol', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Fwd Packets Length Total', 'Bwd Packets Length Total',
    'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packet Length Std',
    'Flow Bytes/s', 'Flow Packets/s',
    'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
    'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
    'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
    'Fwd Header Length', 'Bwd Header Length',
    'Fwd Packets/s', 'Bwd Packets/s',
    'Packet Length Min', 'Packet Length Max', 'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance',
    'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count',
    'URG Flag Count', 'CWE Flag Count', 'ECE Flag Count',
    'Down/Up Ratio', 'Avg Packet Size', 'Avg Fwd Segment Size', 'Avg Bwd Segment Size',
    'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate',
    'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate',
    'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets', 'Subflow Bwd Bytes',
    'Init Fwd Win Bytes', 'Init Bwd Win Bytes',
    'Fwd Act Data Packets', 'Fwd Seg Size Min',
    'Active Mean', 'Active Std', 'Active Max', 'Active Min',
    'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min'
]


def extract_features(dns_string):
    """
    Extract 77 features from a DNS string for attack detection.
    Maps DNS-specific features to the network flow feature space.
    """
    if not dns_string or not isinstance(dns_string, str):
        return np.zeros((1, 77))
    
    dns_string = dns_string.strip().lower()
    features = []
    
    # Feature 0: Protocol
    features.append(17)  # UDP
    
    # Feature 1: Flow Duration
    domain_length = len(dns_string)
    entropy = calculate_entropy(dns_string)
    flow_duration = (domain_length * 1000) + (entropy * 5000)
    features.append(flow_duration)
    
    # Features 2-3: Total Fwd/Bwd Packets
    num_dots = dns_string.count('.')
    features.append(max(1, num_dots))
    features.append(1)
    
    # Features 4-5: Fwd/Bwd Packets Length Total
    fwd_bytes = domain_length * 8
    bwd_bytes = 100
    features.append(fwd_bytes)
    features.append(bwd_bytes)
    
    # Features 6-9: Fwd Packet Length
    features.append(domain_length)
    features.append(min(domain_length, 4))
    features.append(domain_length / 2)
    features.append(domain_length / 4)
    
    # Features 10-13: Bwd Packet Length
    features.append(512)
    features.append(40)
    features.append(200)
    features.append(100)
    
    # Features 14-15: Flow Bytes/s and Packets/s
    features.append(flow_duration / max(flow_duration, 1) * fwd_bytes)
    features.append(flow_duration / max(flow_duration, 1) * 2)
    
    # Features 16-19: Flow IAT
    features.extend([1000, 500, 5000, 10])
    
    # Features 20-24: Fwd IAT
    features.extend([flow_duration, flow_duration/2, flow_duration/4, flow_duration, flow_duration/10])
    
    # Features 25-29: Bwd IAT
    features.extend([50, 25, 10, 100, 5])
    
    # Features 30-33: TCP Flags
    features.extend([0, 0, 0, 0])
    
    # Features 34-35: Header Lengths
    features.extend([40, 40])
    
    # Features 36-37: Packets/s
    features.extend([1, 1])
    
    # Features 38-42: Packet Length
    features.append(4)
    features.append(domain_length)
    features.append(domain_length / 2)
    features.append(domain_length / 4)
    features.append((domain_length / 4) ** 2)
    
    # Features 43-50: Flag Counts
    features.extend([0, 1, 0, 1, 1, 0, 0, 0])
    
    # Feature 51: Down/Up Ratio
    features.append(bwd_bytes / max(fwd_bytes, 1))
    
    # Features 52-54: Average sizes
    features.extend([domain_length/2, domain_length/2, 200])
    
    # Features 55-60: Bulk rates
    features.extend([0, 0, 0, 0, 0, 0])
    
    # Features 61-64: Subflow
    features.extend([num_dots+1, fwd_bytes, 1, bwd_bytes])
    
    # Features 65-66: Init Window
    features.extend([65535, 65535])
    
    # Feature 67: Fwd Act Data Packets
    features.append(num_dots + 1)
    
    # Feature 68: Fwd Seg Size Min
    features.append(4)
    
    # Features 69-72: Active
    features.extend([0, 0, 0, 0])
    
    # Features 73-76: Idle
    features.extend([0, 0, 0, 0])
    
    # DNS-specific features
    digit_ratio = calculate_digit_ratio(dns_string)
    vowel_ratio = calculate_vowel_ratio(dns_string)
    special_chars = count_special_chars(dns_string)
    
    features.append(1 if is_base64_encoded(dns_string) else 0)
    features.append(entropy)
    features.append(num_dots)
    features.append(special_chars)
    features.append(digit_ratio)
    features.append(vowel_ratio)
    features.append(1 if has_long_subdomain(dns_string) else 0)
    features.append(1 if is_malicious_pattern(dns_string) else 0)
    
    while len(features) < 77:
        features.append(0)
    features = features[:77]
    
    return np.array(features).reshape(1, -1)


def calculate_entropy(s):
    if not s:
        return 0
    from collections import Counter
    counts = Counter(s)
    probs = [count / len(s) for count in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def is_base64_encoded(s):
    if len(s) < 4:
        return 0
    base64_pattern = re.compile(r'^[a-zA-Z0-9+/]+=*$')
    if base64_pattern.match(s) and len(s) % 4 == 0:
        try:
            base64.b64decode(s)
            return 1
        except:
            pass
    return 0


def count_special_chars(s):
    special = re.compile(r'[^a-z0-9\.\-_]')
    return len(special.findall(s))


def calculate_digit_ratio(s):
    if not s:
        return 0
    digits = sum(c.isdigit() for c in s)
    return digits / len(s)


def calculate_vowel_ratio(s):
    if not s:
        return 0
    vowels = sum(c in 'aeiou' for c in s)
    return vowels / len(s)


def has_long_subdomain(s):
    parts = s.split('.')
    if len(parts) > 1:
        for part in parts[:-1]:
            if len(part) > 30:
                return 1
    return 0


def is_malicious_pattern(s):
    patterns = [
        r'[a-z0-9]{30,}',
        r'^[a-z0-9]+$',
        r'\.tk$', r'\.ml$', r'\.ga$', r'\.cf$', r'\.gq$',
        r'tunnel', r'dns', r'cmd', r'exfil',
    ]
    for pattern in patterns:
        if re.search(pattern, s):
            return 1
    return 0


def extract_features_from_parquet(parquet_file, row_index=0):
    try:
        df = pd.read_parquet(parquet_file)
    except Exception as e:
        print(f"Error reading parquet file: {e}")
        return None
    
    df = df.drop_duplicates()
    df = df.dropna()
    
    if row_index < 0:
        row_index = len(df) + row_index
    row_index = min(max(row_index, 0), len(df) - 1)
    
    feature_cols = [col for col in FEATURE_COLUMNS if col in df.columns]
    features = df[feature_cols].iloc[row_index].values
    
    return np.array(features).reshape(1, -1)


def extract_features_from_pcap(pcap_file):
    try:
        packets = rdpcap(pcap_file)
    except Exception as e:
        print(f"Error reading pcap file: {e}")
        return None
    
    flow_bytes = {'fwd': 0, 'bwd': 0}
    flow_pkt_count = {'fwd': 0, 'bwd': 0}
    flow_start_time = None
    flow_end_time = None
    packet_lengths = []
    packet_times = []
    
    flag_counts = {'FIN': 0, 'SYN': 0, 'RST': 0, 'PSH': 0, 'ACK': 0, 'URG': 0, 'CWE': 0, 'ECE': 0}
    protocol = 0
    
    for pkt in packets:
        if IP in pkt:
            timestamp = float(pkt.time)
            if flow_start_time is None:
                flow_start_time = timestamp
            flow_end_time = timestamp
            
            if TCP in pkt:
                protocol = 6
            elif UDP in pkt:
                protocol = 17
            elif ICMP in pkt:
                protocol = 1
            
            direction = 'fwd' if pkt[IP].src < pkt[IP].dst else 'bwd'
            
            pkt_len = len(pkt)
            packet_lengths.append(pkt_len)
            flow_bytes[direction] += pkt_len
            flow_pkt_count[direction] += 1
            packet_times.append(timestamp)
            
            if TCP in pkt:
                tcp_flags = str(pkt[TCP].flags)
                if 'F' in tcp_flags: flag_counts['FIN'] += 1
                if 'S' in tcp_flags: flag_counts['SYN'] += 1
                if 'R' in tcp_flags: flag_counts['RST'] += 1
                if 'P' in tcp_flags: flag_counts['PSH'] += 1
                if 'A' in tcp_flags: flag_counts['ACK'] += 1
                if 'U' in tcp_flags: flag_counts['URG'] += 1
                if 'C' in tcp_flags: flag_counts['CWE'] += 1
                if 'E' in tcp_flags: flag_counts['ECE'] += 1
    
    flow_duration = flow_end_time - flow_start_time if flow_start_time and flow_end_time else 1
    
    iats = []
    for i in range(1, len(packet_times)):
        iats.append(packet_times[i] - packet_times[i-1])
    
    f = []
    f.append(protocol)
    f.append(flow_duration * 1000000)
    f.append(flow_pkt_count['fwd'])
    f.append(flow_pkt_count['bwd'])
    f.append(flow_bytes['fwd'])
    f.append(flow_bytes['bwd'])
    
    fwd_lengths = [l for i, l in enumerate(packet_lengths) if i % 2 == 0] if packet_lengths else [0]
    bwd_lengths = [l for i, l in enumerate(packet_lengths) if i % 2 == 1] if packet_lengths else [0]
    
    f.append(max(fwd_lengths) if fwd_lengths else 0)
    f.append(min(fwd_lengths) if fwd_lengths else 0)
    f.append(np.mean(fwd_lengths) if fwd_lengths else 0)
    f.append(np.std(fwd_lengths) if len(fwd_lengths) > 1 else 0)
    
    f.append(max(bwd_lengths) if bwd_lengths else 0)
    f.append(min(bwd_lengths) if bwd_lengths else 0)
    f.append(np.mean(bwd_lengths) if bwd_lengths else 0)
    f.append(np.std(bwd_lengths) if len(bwd_lengths) > 1 else 0)
    
    f.append((flow_bytes['fwd'] + flow_bytes['bwd']) / max(flow_duration, 0.000001))
    f.append((flow_pkt_count['fwd'] + flow_pkt_count['bwd']) / max(flow_duration, 0.000001))
    
    f.append(np.mean(iats) * 1000000 if iats else 0)
    f.append(np.std(iats) * 1000000 if len(iats) > 1 else 0)
    f.append(max(iats) * 1000000 if iats else 0)
    f.append(min(iats) * 1000000 if iats else 0)
    
    fwd_iats = iats[::2] if len(iats) > 1 else [0]
    bwd_iats = iats[1::2] if len(iats) > 1 else [0]
    
    f.append(sum(fwd_iats) * 1000000)
    f.append(np.mean(fwd_iats) * 1000000 if fwd_iats else 0)
    f.append(np.std(fwd_iats) * 1000000 if len(fwd_iats) > 1 else 0)
    f.append(max(fwd_iats) * 1000000 if fwd_iats else 0)
    f.append(min(fwd_iats) * 1000000 if fwd_iats else 0)
    
    f.append(sum(bwd_iats) * 1000000)
    f.append(np.mean(bwd_iats) * 1000000 if bwd_iats else 0)
    f.append(np.std(bwd_iats) * 1000000 if len(bwd_iats) > 1 else 0)
    f.append(max(bwd_iats) * 1000000 if bwd_iats else 0)
    f.append(min(bwd_iats) * 1000000 if bwd_iats else 0)
    
    f.extend([flag_counts['PSH'], flag_counts['PSH'], flag_counts['URG'], flag_counts['URG']])
    f.extend([flow_bytes['fwd'], flow_bytes['bwd']])
    f.append(flow_pkt_count['fwd'] / max(flow_duration, 0.000001))
    f.append(flow_pkt_count['bwd'] / max(flow_duration, 0.000001))
    
    f.append(min(packet_lengths) if packet_lengths else 0)
    f.append(max(packet_lengths) if packet_lengths else 0)
    f.append(np.mean(packet_lengths) if packet_lengths else 0)
    f.append(np.std(packet_lengths) if len(packet_lengths) > 1 else 0)
    f.append(np.var(packet_lengths) if len(packet_lengths) > 1 else 0)
    
    f.extend([flag_counts['FIN'], flag_counts['SYN'], flag_counts['RST'], flag_counts['PSH'],
              flag_counts['ACK'], flag_counts['URG'], flag_counts['CWE'], flag_counts['ECE']])
    
    f.append(flow_bytes['bwd'] / max(flow_bytes['fwd'], 1))
    f.append(np.mean(packet_lengths) if packet_lengths else 0)
    f.append(np.mean(fwd_lengths) if fwd_lengths else 0)
    f.append(np.mean(bwd_lengths) if bwd_lengths else 0)
    
    f.extend([0, 0, 0, 0, 0, 0])
    f.extend([flow_pkt_count['fwd'], flow_bytes['fwd'], flow_pkt_count['bwd'], flow_bytes['bwd']])
    f.extend([flow_bytes['fwd'] if flow_pkt_count['fwd'] > 0 else 0,
              flow_bytes['bwd'] if flow_pkt_count['bwd'] > 0 else 0])
    f.append(flow_pkt_count['fwd'])
    f.append(min(fwd_lengths) if fwd_lengths else 0)
    f.extend([0, 0, 0, 0, 0, 0, 0, 0])
    
    while len(f) < 77:
        f.append(0)
    f = f[:77]
    
    return np.array(f).reshape(1, -1)
