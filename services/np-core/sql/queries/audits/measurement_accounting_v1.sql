-- @version: 1
-- @description: Measurement-class accounting for one snapshot.
-- @consumer: build verification, export parity
--
-- Counts observations against the three outputs they can land in. 'residual' must be zero; a
-- non-zero value means an observation fell through every branch, which is the defect this view
-- exists to make visible.

WITH obs AS (
    SELECT source_activity_id FROM npn.source_disposition
    WHERE snapshot_id = %(snapshot_id)s AND disposition = 'quantitative_observation'
)
SELECT
    (SELECT count(*) FROM obs) AS observations,
    (SELECT count(*) FROM npn.atomic_label WHERE snapshot_id = %(snapshot_id)s) AS point_labels,
    (SELECT count(*) FROM npn.interval_evidence WHERE snapshot_id = %(snapshot_id)s) AS intervals,
    (SELECT count(*) FROM npn.approximate_evidence WHERE snapshot_id = %(snapshot_id)s) AS approximate,
    (SELECT count(*) FROM obs o
      WHERE NOT EXISTS (SELECT 1 FROM npn.atomic_label l
                         WHERE l.snapshot_id = %(snapshot_id)s AND l.source_activity_id = o.source_activity_id)
        AND NOT EXISTS (SELECT 1 FROM npn.interval_evidence i
                         WHERE i.snapshot_id = %(snapshot_id)s AND i.source_activity_id = o.source_activity_id)
        AND NOT EXISTS (SELECT 1 FROM npn.approximate_evidence p
                         WHERE p.snapshot_id = %(snapshot_id)s AND p.source_activity_id = o.source_activity_id)
    ) AS residual
