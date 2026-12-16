"""PostgreSQL relational schema for DataTrust 2.0 biomedical research workbench."""

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import declarative_base, relationship

from config.settings import settings

RESEARCH_SCHEMA = "bio_research"

Base = declarative_base()


class DatasetProvenance(Base):
    __tablename__ = "dataset_provenance"
    __table_args__ = {"schema": RESEARCH_SCHEMA}

    provenance_id = Column(Integer, primary_key=True, autoincrement=True)
    source_resource = Column(String(100), nullable=False)
    api_endpoint = Column(Text, nullable=False)
    target_chembl_id = Column(String(50), index=True, nullable=True)
    retrieved_at_utc = Column(DateTime(timezone=True), nullable=False)
    reported_sample_size = Column(Integer, nullable=False)
    query_params_json = Column(Text, nullable=True)
    snapshot_filename = Column(String(255), nullable=False)
    license_terms = Column(Text, nullable=False)


class DimDocument(Base):
    __tablename__ = "dim_documents"
    __table_args__ = {"schema": RESEARCH_SCHEMA}

    document_chembl_id = Column(String(50), primary_key=True)
    source_label = Column(String(150), nullable=False)
    target_chembl_id = Column(String(50), index=True, nullable=True)
    provenance_id = Column(
        Integer,
        ForeignKey(f"{RESEARCH_SCHEMA}.dataset_provenance.provenance_id"),
        nullable=True,
    )

    assays = relationship("DimAssay", back_populates="document")


class DimAssay(Base):
    __tablename__ = "dim_assays"
    __table_args__ = {"schema": RESEARCH_SCHEMA}

    assay_chembl_id = Column(String(50), primary_key=True)
    document_chembl_id = Column(
        String(50),
        ForeignKey(f"{RESEARCH_SCHEMA}.dim_documents.document_chembl_id"),
        index=True,
        nullable=False,
    )
    target_chembl_id = Column(String(50), index=True, nullable=True)
    assay_type = Column(String(20), index=True, nullable=True)
    assay_description = Column(Text, nullable=True)

    document = relationship("DimDocument", back_populates="assays")
    activities = relationship("FactBioactivity", back_populates="assay")


class FactBioactivity(Base):
    __tablename__ = "fact_bioactivities"
    __table_args__ = {"schema": RESEARCH_SCHEMA}

    activity_id = Column(BigInteger, primary_key=True, autoincrement=False)
    assay_chembl_id = Column(
        String(50),
        ForeignKey(f"{RESEARCH_SCHEMA}.dim_assays.assay_chembl_id"),
        index=True,
        nullable=False,
    )
    molecule_chembl_id = Column(String(50), index=True, nullable=True)

    raw_type = Column(String(50), nullable=True)
    raw_relation = Column(String(20), nullable=True)
    raw_value = Column(Float, nullable=True)
    raw_units = Column(String(50), index=True, nullable=True)

    standard_type = Column(String(50), index=True, nullable=True)
    standard_relation = Column(String(20), nullable=True)
    standard_value = Column(Float, nullable=True)
    standard_units = Column(String(50), index=True, nullable=True)

    data_validity_comment = Column(String(120), index=True, nullable=True)
    data_validity_description = Column(Text, nullable=True)

    assay = relationship("DimAssay", back_populates="activities")
    perturbations = relationship("ExperimentPerturbation", back_populates="activity")


class ExperimentPerturbation(Base):
    __tablename__ = "experiment_perturbations"
    __table_args__ = {"schema": RESEARCH_SCHEMA}

    perturbation_id = Column(Integer, primary_key=True, autoincrement=True)
    activity_id = Column(
        BigInteger,
        ForeignKey(f"{RESEARCH_SCHEMA}.fact_bioactivities.activity_id"),
        index=True,
        nullable=False,
    )
    perturbation_type = Column(String(80), index=True, nullable=False)
    original_value = Column(Float, nullable=True)
    modified_value = Column(Float, nullable=True)
    original_units = Column(String(50), nullable=True)
    modified_units = Column(String(50), nullable=True)
    injection_run_id = Column(String(100), index=True, nullable=False)
    is_injected_error = Column(Boolean, nullable=False, default=True)

    activity = relationship("FactBioactivity", back_populates="perturbations")


def init_database() -> None:
    """Create the bio_research schema and tables in PostgreSQL."""
    engine = create_engine(settings.database_url)
    with engine.connect() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {RESEARCH_SCHEMA};"))
        conn.commit()
    Base.metadata.create_all(bind=engine)
    print(f"Successfully initialized {RESEARCH_SCHEMA} schema and tables in PostgreSQL.")


if __name__ == "__main__":
    init_database()