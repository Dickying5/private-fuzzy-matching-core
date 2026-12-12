"""Multi-attribute privacy-preserving matching extension.

Two interface layers:

* ``MatchRecord`` + ``MultiAttributeConfig`` -- V1 fixed name+DOB prototype.
* ``AttributeSchema`` + ``AttributeRecord`` -- general interface for arbitrary
  attribute sets, where dimensions and layout are derived declaratively while
  the protocol structure stays unchanged.
* ``multi_attribute.dataset`` -- CSV to ``AttributeRecord`` data layer for
  loading FEBRL, synthetic datasets, and similar tabular files into the
  schema-driven interface.
"""

from . import kinds  # noqa: F401  (register built-in attribute kinds)
from .config import MultiAttributeConfig
from .dataset import (
    AttributeQuery,
    apply_labels,
    load_attribute_queries,
    load_attribute_records,
    load_dataset_pair,
    load_febrl_pair,
)
from .encoder import (
    attribute_similarities,
    encode_attribute_matrix,
    encode_record_vectors,
    plaintext_similarity,
)
from .model import AttributeRecord, MatchRecord, record_values
from .registry import (
    AttributeBlock,
    RegistryError,
    encode_attribute,
    get_kind,
    register_encoder,
    registered_kinds,
    unregister_encoder,
)
from .schema import (
    AttributeSchema,
    AttributeSpec,
    SchemaError,
    resolve_schema,
    schema_from_json_file,
)

__all__ = [
    # V1 compatibility
    "MatchRecord",
    "MultiAttributeConfig",
    "encode_record_vectors",
    "plaintext_similarity",
    # General schema interface
    "AttributeRecord",
    "AttributeSchema",
    "AttributeSpec",
    "SchemaError",
    "record_values",
    "resolve_schema",
    "schema_from_json_file",
    # Encoder registry
    "AttributeBlock",
    "RegistryError",
    "encode_attribute",
    "encode_attribute_matrix",
    "attribute_similarities",
    "get_kind",
    "register_encoder",
    "registered_kinds",
    "unregister_encoder",
    # CSV data layer
    "AttributeQuery",
    "apply_labels",
    "load_attribute_queries",
    "load_attribute_records",
    "load_dataset_pair",
    "load_febrl_pair",
]
