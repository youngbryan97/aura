"""Surface syntax for an address embedded in text."""

import re

# A URI comes first because it can contain strings shaped like other addresses.
OPAQUE_SPAN_RE = re.compile(
    r"""(?:
        [a-z][a-z0-9+.\-]*://\S+                      # a URL of any scheme
      | (?<![\w])~?/[\w.\-~]+(?:/[\w.\-~]+)+/?        # an absolute-ish path
      | (?<![\w])[\w.\-]+/[\w.\-]+(?:/[\w.\-]+)*      # a relative path
      | \b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b   # a UUID
      | \b[0-9a-f]{16,}\b                             # a long hex digest
    )""",
    re.IGNORECASE | re.VERBOSE,
)
