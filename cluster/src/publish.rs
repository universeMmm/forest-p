//! Publish an already-synced temporary file in the destination directory.
use std::{io, path::Path};

#[cfg(not(windows))]
pub(crate) fn replace(temp: &Path, path: &Path) -> io::Result<()> {
    std::fs::rename(temp, path)?;
    std::fs::File::open(path.parent().unwrap())?.sync_all()
}

#[cfg(windows)]
pub(crate) fn replace(temp: &Path, path: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
    };

    // Both names are in the same directory. Canonicalizing the parent also
    // gives Win32 an absolute, extended-length path for either name.
    if temp.parent() != path.parent() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "journal replacement must stay in one directory",
        ));
    }
    let directory = std::fs::canonicalize(path.parent().unwrap())?;
    let wide = |p: &Path| {
        directory
            .join(p.file_name().unwrap())
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect::<Vec<u16>>()
    };
    let (from, to) = (wide(temp), wide(path));
    // SAFETY: both NUL-terminated paths remain live for the entire call.
    if unsafe {
        MoveFileExW(
            from.as_ptr(),
            to.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
