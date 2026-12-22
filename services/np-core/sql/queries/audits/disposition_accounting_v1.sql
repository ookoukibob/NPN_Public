-- @version: 1
-- @description: Snapshot-wide disposition accounting.
-- @consumer: build verification, reporting

SELECT disposition, count(*)::bigint AS n
FROM npn.source_disposition
WHERE snapshot_id = %(snapshot_id)s
GROUP BY disposition
ORDER BY disposition
