"""A runtime-owned inquiry source and its typed capability arguments."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InquirySource:
    """One source name a registered, read-only capability can actually address.

    The label comes from the resource owner and serves as its canonical name.
    A shelf can carry extra parameters to restrict execution to that shelf.
    Access and record kind are declared properties of the source. A
    principal-owned source may be addressed as the caller's resource.
    """

    identity: str
    label: str
    root: str
    parameters: tuple[tuple[str, str], ...] = ()
    available: bool = True
    aliases: tuple[str, ...] = ()
    adverbial_labels: tuple[str, ...] = ()
    access: str = ""
    record_kind: str = ""
    principal_owned: bool = False
    parent_label: str = ""

    def __post_init__(self) -> None:
        if type(self.parent_label) is not str or (
            self.parent_label and (not self.parent_label.strip() or self.parent_label == self.label)
        ):
            raise ValueError("the parent label must name another source in the same catalog")
        if not all(isinstance(value, str) and value.strip() for value in (self.identity, self.label, self.root)):
            raise ValueError("an inquiry source needs an identity, label and provenance")
        if any(not isinstance(name, str) or not name.isidentifier() or not isinstance(value, str) or not value
               for name, value in self.parameters):
            raise ValueError("inquiry source parameters must name typed input fields")
        if any(type(alias) is not str or not alias.strip() for alias in (*self.aliases, *self.adverbial_labels)):
            raise ValueError("an inquiry source alias needs a nonempty name")
        if len(dict(self.parameters)) != len(self.parameters):
            raise ValueError("inquiry source parameters must have distinct names")
