# Florence-2-base 40-Frame Evaluation Report (Phase 6)

- **Frames evaluated**: `40`
- **Object Precision**: `0.714` (`TP=40, FP=16`)
- **Object Recall**: `0.69` (`TP=40, FN=18`)
- **Attribute Accuracy** (`carried_items` + `posture`): `0.44` (`22/50`)
- **Seconds per frame (avg)**: `46.094s` (includes cache hits where cached)
- **Peak Memory**: `0.0 MB`

## Per-Scenario Breakdown & Cloud Comparison

| Group | Frames | Obj Prec | Obj Rec | Fired Rules | Expected Hits | False Alerts | Cloud (`demo.db`) Alerts |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| car_tampering | 6 | 1.0 | 1.0 | `['night_person', 'fire_smoke_hazard', 'vehicle_tampering', 'night_person']` | `1/1` | `['fire_smoke_hazard']` | `['vehicle_tampering']` |
| normal_night_street | 6 | 0.636 | 0.7 | `['night_person', 'night_person', 'loitering', 'fire_smoke_hazard', 'night_person']` | `0/0` | `['fire_smoke_hazard']` | `['vehicle_tampering']` |
| atm_crowbar | 8 | 0.533 | 1.0 | `['fire_smoke_hazard', 'vehicle_tampering', 'night_person']` | `1/1` | `['fire_smoke_hazard']` | `['night_person', 'loitering', 'night_person']` |
| house_intruder_and_empty | 12 | 0.5 | 0.417 | `['night_person', 'night_person', 'night_person', 'night_person', 'night_person', 'night_person']` | `1/1` | `[]` | `['night_person', 'night_person', 'night_person', 'loitering', 'night_person', 'night_person', 'night_person', 'loitering', 'person_near_vehicle', 'loitering', 'night_person', 'night_person', 'person_near_vehicle', 'night_person', 'loitering']` |
| fire_scene | 8 | 1.0 | 0.5 | `['fire_smoke_hazard', 'probable_responder', 'probable_responder', 'probable_responder', 'probable_responder', 'probable_responder', 'probable_responder', 'probable_responder', 'probable_responder', 'probable_responder', 'probable_responder']` | `1/1` | `[]` | `[]` |

## Failures & Discrepancies

- car_tampering/F005 posture: pred=['unknown'] exp=crouching
- normal_night_street/F009: pred=['animal', 'car'] vs exp=['car', 'person']
- normal_night_street/F009 carried: pred=[] exp=['backpack']
- normal_night_street/F009 posture: pred=[] exp=walking
- normal_night_street/F010: pred=['animal', 'car'] vs exp=['car', 'person']
- normal_night_street/F010 carried: pred=[] exp=['backpack']
- normal_night_street/F010 posture: pred=[] exp=walking
- normal_night_street/F011: pred=['car'] vs exp=['car', 'person']
- normal_night_street/F011 carried: pred=[] exp=['backpack']
- normal_night_street/F011 posture: pred=[] exp=walking
- normal_night_street/F012: pred=['car', 'person'] vs exp=['car']
- normal_night_street/F013: pred=['car', 'person'] vs exp=['car']
- atm_crowbar/F005: pred=['bus', 'person'] vs exp=['person']
- atm_crowbar/F006: pred=['bus', 'person'] vs exp=['person']
- atm_crowbar/F007: pred=['bus', 'person'] vs exp=['person']
- atm_crowbar/F008: pred=['bus', 'person'] vs exp=['person']
- atm_crowbar/F008 carried: pred=['backpack'] exp=['backpack', 'crowbar']
- atm_crowbar/F008 posture: pred=['standing'] exp=crouching
- atm_crowbar/F009: pred=['bus', 'person'] vs exp=['person']
- atm_crowbar/F009 carried: pred=['backpack'] exp=['backpack', 'crowbar']
- atm_crowbar/F010: pred=['bus', 'person'] vs exp=['person']
- atm_crowbar/F010 carried: pred=['backpack'] exp=['backpack', 'crowbar']
- atm_crowbar/F011: pred=['bus', 'person'] vs exp=['person']
- atm_crowbar/F011 posture: pred=['walking'] exp=standing
- atm_crowbar/F012 carried: pred=[] exp=['backpack']
- atm_crowbar/F012 posture: pred=['walking'] exp=standing
- house_intruder_and_empty/F001: pred=['person'] vs exp=[]
- house_intruder_and_empty/F005: pred=['person'] vs exp=[]
- house_intruder_and_empty/F006: pred=['person'] vs exp=[]
- house_intruder_and_empty/F012: pred=[] vs exp=['bicycle', 'person']
- house_intruder_and_empty/F012 posture: pred=[] exp=running
- house_intruder_and_empty/F013: pred=['person'] vs exp=['bicycle', 'person']
- house_intruder_and_empty/F013 posture: pred=['walking'] exp=running
- house_intruder_and_empty/F014: pred=[] vs exp=['bicycle', 'person']
- house_intruder_and_empty/F014 posture: pred=[] exp=running
- house_intruder_and_empty/F015 posture: pred=['walking'] exp=running
- house_intruder_and_empty/F016: pred=['motorcycle', 'person'] vs exp=['bicycle', 'person']
- house_intruder_and_empty/F016 posture: pred=['standing', 'walking'] exp=running
- house_intruder_and_empty/F017: pred=['motorcycle', 'person'] vs exp=['bicycle', 'person']
- house_intruder_and_empty/F017 posture: pred=['standing', 'walking'] exp=running