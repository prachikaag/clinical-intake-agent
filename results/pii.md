# PII redaction: 50 synthetic notes with planted identifiers

| Engine | Recall | Precision | Clinical facts kept | ADDRESS | DATE | EMAIL | LOCATION | MRN | PERSON | PHONE | SSN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| regex only | 72.1% | 100.0% | 100.0% | 100% | 100% | 100% | 0% | 100% | 44% | 100% | 100% |
| presidio + regex | 99.6% | 95.6% | 94.5% | 100% | 100% | 100% | 100% | 100% | 99% | 100% | 100% |
