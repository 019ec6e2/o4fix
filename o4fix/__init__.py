"""o4fix - repair gyro/attitude artifacts in DJI O4 Pro air unit footage.

The DJI O4 Pro embeds attitude quaternions in its MP4 files (djmd/dbgi
metadata tracks). Some firmware revisions produce corrupted samples --
impulses, stalls and catch-up jumps -- that show up as jitters and stumbles
after gyro-based stabilization (Gyroflow or the in-camera EIS pipeline).

o4fix extracts the attitude stream, detects the artifacts, repairs them,
and writes the cleaned quaternions back into a copy of the MP4 (video bits
untouched), plus optionally a Gyroflow gcsv log.
"""

__version__ = "0.1.0"
