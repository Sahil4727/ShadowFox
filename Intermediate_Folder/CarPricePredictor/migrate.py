from Basic import db, app
from sqlalchemy import text

with app.app_context():
    db.session.execute(text("ALTER TABLE car_prediction ADD COLUMN car_name VARCHAR(100);"))
    db.session.commit()
    print("Column added successfully!")
