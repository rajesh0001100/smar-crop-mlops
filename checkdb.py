
from sqlalchemy import text
from backend.database import engine

print("Database:", engine.url.database)
print("Database type:", engine.dialect.name)

with engine.connect() as connection:
    result = connection.execute(
        text("""
            SELECT current_database(),
                   current_schema()
        """)
    )

    print("Connected database:", result.fetchone())

    count = connection.execute(
        text("SELECT COUNT(*) FROM crop_feedback")
    )

    print("Existing feedback records:", count.scalar())
