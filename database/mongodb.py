
import logging
import streamlit as st
from pymongo import MongoClient
from datetime import datetime, timezone

from agents.internal.monitoring import log_event, sanitize_text

try:
    MONGO_URI = st.secrets["MONGO_URI"]

    client = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=10000,
        connectTimeoutMS=10000
    )

    client.admin.command("ping")

    print("MongoDB Atlas Connected Successfully!")

except Exception as e:
    log_event(
        "db_connection_blocked",
        level=logging.ERROR,
        operation="mongodb_startup_ping",
        status="blocked",
        error_type=type(e).__name__,
        error_summary=sanitize_text(e),
    )
    raise RuntimeError(
        f"MongoDB Atlas Connection Failed: {e}"
    )


db = client["tender_audit_db"]

tenders_collection = db["tenders"]
vendors_collection = db["vendors"]
results_collection = db["evaluation_results"]


def current_time():
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)

def save_tender(tender_name, requirements):

    data = {
        "tender_name": tender_name,
        "requirements": requirements,
        "created_at": current_time()
    }

    result = tenders_collection.insert_one(data)

    return result.inserted_id


def get_tender(tender_name):

    return tenders_collection.find_one(
        {"tender_name": tender_name},
        {"_id": 0}
    )


def get_all_tenders():

    return list(
        tenders_collection.find({}, {"_id": 0})
    )



def save_vendor(
    vendor_name,
    tender_name,
    pdf_path
):

    data = {
        "vendor_name": vendor_name,
        "tender_name": tender_name,
        "pdf_path": pdf_path,
        "created_at": current_time()
    }

    result = vendors_collection.insert_one(data)

    return result.inserted_id


def get_vendor(vendor_name):

    return vendors_collection.find_one(
        {"vendor_name": vendor_name},
        {"_id": 0}
    )


def get_all_vendors():


    return list(
        vendors_collection.find({}, {"_id": 0})
    )


def save_evaluation_result(
    vendor_name,
    tender_name,
    status,
    score,
    document_results
):

    data = {
        "vendor_name": vendor_name,
        "tender_name": tender_name,
        "status": status,
        "score": score,
        "document_results": document_results,
        "created_at": current_time()
    }

    result = results_collection.insert_one(data)

    return result.inserted_id


def get_vendor_result(vendor_name):

    return results_collection.find_one(
        {"vendor_name": vendor_name},
        {"_id": 0}
    )


def get_all_results():

    return list(
        results_collection.find({}, {"_id": 0})
    )


def delete_vendor(vendor_name):


    vendors_collection.delete_one(
        {"vendor_name": vendor_name}
    )

    results_collection.delete_many(
        {"vendor_name": vendor_name}
    )


def delete_tender(tender_name):
   

    tenders_collection.delete_one(
        {"tender_name": tender_name}
    )

    vendors_collection.delete_many(
        {"tender_name": tender_name}
    )

    results_collection.delete_many(
        {"tender_name": tender_name}
    )


def check_database_connection():


    try:
        client.admin.command("ping")
        return True

    except Exception as e:
        log_event(
            "db_health_check_blocked",
            level=logging.ERROR,
            operation="check_database_connection",
            status="blocked",
            error_type=type(e).__name__,
            error_summary=sanitize_text(e),
        )
        print(f"Database connection error: {e}")
        return False
