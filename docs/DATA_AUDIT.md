# Local audit snapshot (2026-12-12)

- Downloaded 3,325 original files from the public CC BY sources described in DATA_SOURCES.md.
- Joined the existing three-fruit images with their quality labels by SHA-256.
- Removed 832 duplicate-byte candidate entries; retained 2,897 images.
- Candidate distribution: apple 129 (80 fresh/49 rotten), banana 138 (87/51), orange 131 (85/46), mango 2,000 (1000/1000), dragon fruit 499 (229/270).
- Perceptual grouping is provisional. A large mango group showed that image counts do not equal independent-fruit counts. Weighted group allocation keeps large clusters together; the split must not be described as physically independent without further review.
- The source images for dragon-fruit Black_Rot include damaged/mummified fruit on plants. Their domain differs from post-harvest fruit; validation must discuss this limitation.
- The alternative 2023 Dragon Fruit Quality Grading ZIP was investigated but returned HTTP 403 on download. It was not used and access restrictions were not bypassed.
- A reproducible exploratory training workflow runs on Linux, with mandatory human confirmation retained for candidates. Validation scores are exploratory; no independent test claim is made.

All raw downloads remain local under datasets/ and are excluded from Git. The workflow recreates them from cited sources and checks hashes.
