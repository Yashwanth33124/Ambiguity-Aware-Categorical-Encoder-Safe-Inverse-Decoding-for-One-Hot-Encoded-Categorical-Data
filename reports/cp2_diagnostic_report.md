# CP2 Diagnostic Report — Ambiguity-Aware Encoder

**Generated:** 2026-09-25T19:03:13.648408
**scikit-learn version:** 1.6.1
**Python version:** 3.11.15 (main, Jul 23 2026, 14:42:43) [MSC v.1944 64 bit (AMD64)]

## 1. System Architecture

```
┌─────────────────────────────────┐
│    AmbiguityAwareEncoder         │
│  ┌───────────────────────────┐  │
│  │  scikit-learn OneHotEncoder │  │
│  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │
│  │  Schema Builder            │  │
│  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │
│  │  Provenance Recorder       │  │
│  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │
│  │  Ambiguity Detector        │  │
│  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │
│  │  Inverse Policy Engine     │  │
│  │  ├─ SentinelPolicy         │  │
│  │  ├─ ProvenancePolicy       │  │
│  │  └─ StrictPolicy           │  │
│  └───────────────────────────┘  │
└─────────────────────────────────┘
```

## 2. Policy Behavior Comparison

| Policy     | 'cat' (dropped)   | 'fish' (unknown)   | Distinguishable?   |
|------------|-------------------|--------------------|--------------------|
| Sentinel   | <AMBIGUOUS>       | <AMBIGUOUS>        | ⚠ Same             |
| Provenance | cat               | <UNKNOWN>          | ✓                  |
| Strict     | ERROR (rejected)  | ERROR (rejected)   | ⚠ Same             |

## 3. Provenance Record Example

**Input:**
```
  Row 0: ['A', 'Y']   — col0=dropped, col1=active
  Row 1: ['B', 'X']   — col0=active,  col1=dropped
  Row 2: ['D', 'W']   — col0=unknown, col1=unknown
```

**Provenance Matrix:**

|       | Feature 0                 | Feature 1                 |
|-------|---------------------------|---------------------------|
| Row 0 | known_dropped (⚠ ambig)   | known_active (clear)      |
| Row 1 | known_active (clear)      | known_dropped (⚠ ambig)   |
| Row 2 | unknown_ignored (⚠ ambig) | unknown_ignored (⚠ ambig) |

**Decoded with ProvenancePolicy:**
```
  Row 0: ['A', 'Y']
  Row 1: ['B', 'X']
  Row 2: ['<UNKNOWN>', '<UNKNOWN>']
```

## 4. Ambiguity Detection Statistics

- **drop=None**: 0 ambiguous cells, 0 ambiguous rows out of 3
- **drop='first'**: 2 ambiguous cells, 2 ambiguous rows out of 3
- **drop='if_binary'**: 2 ambiguous cells, 2 ambiguous rows out of 3

## 5. Schema Information

- Features: 2
- Ambiguity possible: True

  - Feature 0: 3 categories, dropped='A'
  - Feature 1: 3 categories, dropped='X'

## 6. Conclusion

The CP2 contribution successfully resolves the ambiguity identified in CP1:

1. **Sentinel Policy**: Marks ambiguous cells with a visible sentinel — no silent corruption
2. **Provenance Policy**: Uses transformation metadata to recover true original values
3. **Strict Policy**: Fails fast on any ambiguity — safe for critical pipelines

All three policies preserve unambiguous round-trip fidelity.