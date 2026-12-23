//! Opens the object store that holds the index.

use std::sync::Arc;

use object_store::{
    ObjectStore,
    aws::AmazonS3Builder,
    local::LocalFileSystem,
    prefix::PrefixStore,
};

/// `source` is `s3://bucket/optional/prefix`, or the path of a local folder.
///
/// For S3 the credentials, region and endpoint come from the usual environment variables
/// (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ENDPOINT`,
/// `AWS_ALLOW_HTTP` for a local MinIO, ...).
pub fn open_store(source: &str) -> Result<Arc<dyn ObjectStore>, String> {
    let store: Arc<dyn ObjectStore> = if let Some(rest) = source.strip_prefix("s3://") {
        let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
        if bucket.is_empty() {
            return Err("the S3 source needs a bucket name: s3://bucket/prefix".into());
        }
        let s3 = AmazonS3Builder::from_env()
            .with_bucket_name(bucket)
            .build()
            .map_err(|e| format!("cannot set up the S3 client: {e}"))?;
        if prefix.trim_matches('/').is_empty() {
            Arc::new(s3)
        } else {
            Arc::new(PrefixStore::new(s3, prefix.trim_matches('/').to_string()))
        }
    } else {
        Arc::new(
            LocalFileSystem::new_with_prefix(source)
                .map_err(|e| format!("cannot open the folder {source}: {e}"))?,
        )
    };
    Ok(store)
}
