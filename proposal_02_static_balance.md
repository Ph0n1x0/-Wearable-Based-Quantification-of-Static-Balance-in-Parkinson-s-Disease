# Project Proposal 2: Wearable-Based Quantification of Static Balance in Parkinson's Disease

---

## Background

Postural instability is a hallmark of Parkinson's Disease (PD) and a major
contributor to falls, reduced mobility, and declining quality of life. Static
balance assessment typically relies on force plates or pressure walkways
measuring Centre of Pressure (CoP) sway, but such equipment is only available in
clinical settings. Wearable IMUs worn at the lower back offer a portable proxy
for Center of Mass (CoM) dynamics that could enable assessment anywhere.

The WearGait-PD dataset includes a dedicated balance task with six
quiet-standing conditions of increasing difficulty, each lasting approximately
10 seconds. Participants stepped onto the pressure mat, performed the condition,
then stepped off — providing a natural segmentation cue:

| Condition | Feet position | Vision |
|-----------|---------------|--------|
| B1 | Shoulder-width apart | Eyes open |
| B2 | Shoulder-width apart | Eyes closed |
| B3 | Together | Eyes open |
| B4 | Together | Eyes closed |
| B5 | Right heel touching left toe (tandem) | Eyes open |
| B6 | Left heel touching right toe (tandem) | Eyes open |

Probably, we will skip tandem tasks in this project. These trials are
synchronised with the ProtoKinetics Zeno pressure walkway and sensorised insoles
(Moticon OpenGo), which provides reference CoP measurements. Available clinical
anchors include MDS-UPDRS (parts I–IV), Modified Hoehn and Yahr (mH&Y) scale,
DBS status, medication type/dose and time since last dose.

---

## Objectives

### Phase 1 -- Algorithm development and feature extraction

Implement a signal processing pipeline to segment individual balance trials from
the six conditions of the balance task.

Balance features are computed from the horizontal-plane acceleration (AP and ML
directions) of the lower-back IMU placed at L5 (primary sensor; other locations
possible), following the iSway approach of Mancini et al. (2012). The same
algorithm can be applied with slight adaptations to CoP data from the pressure
walkway or the sensorised insoles, enabling a direct comparison between IMU- and
CoP-derived features.

From each segmented trial, extract the following features:

| Feature | Definition |
|---------|------------|
| Path length | Total displacement of the acceleration trajectory (horizontal plane) |
| Sway area | Area of the 95% confidence ellipse of the horizontal plane acceleration signal |
| RMS | Root mean square of horizontal plane magnitude acceleration |
| Peak frequency | Frequency with highest spectral power |
| Power frequency band | Frequency band containing 80% of spectral power |
| Sample entropy | Regularity of the acceleration signal |

Features can be further aggregated per condition.

### Phase 2 -- Technical validation

The same features computed from the IMU acceleration signal in Phase 1 are
applied to the CoP signal from the pressure walkway (and/or sensorised insoles)
as the reference system, using the same algorithm with slight adaptations.

**Concurrent validity** -- Compare each IMU-derived feature to its
corresponding reference CoP-derived equivalent across all conditions and
participants. Assess the degree of agreement between the two systems.

### Phase 3 -- Clinical validation

**Convergent validity:** Correlate IMU-derived balance features with the
available clinical anchors in the dataset.

**Known-group validity:** Assess whether balance features can discriminate
between HC and PD participants, and between PD subgroups reflecting different
stages of disease progression, based on the clinical anchors available in the
dataset.

---

## Suggested Timelines

| Phase | Activity | Duration |
|-------|----------|----------|
| 1 | Data access, preprocessing, exploratory data analysis of balance trials | Week 1-2 |
| 2 | Balance feature extraction from IMU signals | Week 3-4 |
| 3 | Technical validation: segmentation accuracy and feature agreement vs walkway | Week 5-6 |
| 4 | Clinical validation: convergent and known-group validity; reporting | Week 7-8 |

---

## References

- Mancini M, et al. (2012). ISway: a sensitive, valid and reliable measure of
  postural control. *J NeuroEngineering Rehabil*.
- Duarte M & Freitas SMSF (2010). Revision of posturography based on force plate
  for balance evaluation. *Rev Bras Fisioter*.
- WearGait-PD dataset. DOI:
  [10.7303/syn52540892](https://doi.org/10.7303/syn52540892)
