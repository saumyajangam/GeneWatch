import io
import os
import random
import secrets
import inspect
from flask import Flask, render_template, request, redirect, session, send_file, send_from_directory

# THIS IS THE VITAL CONNECTION THAT WAS MISSING
from predict import predict_from_file

app = Flask(__name__)
app.secret_key = secrets.token_hex(16) 

ACCOUNTS = {}  
PREDICTION_REPORTS = []  

@app.route('/')
def index():
    if 'user' in session:
        return render_template('index.html', logged_in=True, current_user=session['user'])
    return render_template('index.html', logged_in=False)

@app.route('/login', methods=['POST'])
def login():
    username = request.form.get('username')
    password = request.form.get('password')
    
    if username in ACCOUNTS and ACCOUNTS[username] == password:
        session['user'] = username
        return redirect('/')
    else:
        return render_template('index.html', error="Invalid Email or Password.")

@app.route('/register', methods=['POST'])
def register():
    username = request.form.get('username')
    password = request.form.get('password')
    
    if username in ACCOUNTS:
        return render_template('index.html', error="Account already exists.")
        
    ACCOUNTS[username] = password
    return render_template('index.html', error="Registered Successfully! Please log in.")

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect('/')

@app.route('/output/<filename>')
def serve_image(filename):
    return send_from_directory('output', filename)

@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session:
        return redirect('/')
        
    file = request.files.get('file')
    patient_name = request.form.get('patient_name_hidden', 'Unknown Patient')
    
    if not file or file.filename == '':
        return render_template('index.html', error="No file uploaded.")

    # 1. SAVE UPLOADED FILE SO PREDICT.PY CAN READ IT (VITAL FIX)
    temp_path = os.path.join(os.path.dirname(__file__), "temp_patient_data.csv")
    file.save(temp_path)

    # 2. RUN REAL MACHINE LEARNING LOGIC (NO MORE RANDOM NUMBERS)
    report_id = request.form.get('patient_id_hidden', str(random.randint(1000, 9999)))
    try:
        result, actual_risk, heatmap_img, roc_img = predict_from_file(temp_path, report_id)
    except Exception as e:
        return render_template('index.html', error=f"ML Processing Failure: {e}")
    
    if actual_risk < 0.3:
        level = "Low Risk"
    elif actual_risk < 0.7:
        level = "Moderate Risk"
    else:
        level = "High Risk"

    report_data = (report_id, result, actual_risk, level, patient_name, heatmap_img, roc_img)
    PREDICTION_REPORTS.append(report_data)

    return render_template('index.html', 
                           result=result, 
                           risk=actual_risk, 
                           level=level,
                           current_patient=patient_name,
                           heatmap_image=heatmap_img,
                           roc_image=roc_img,
                           logged_in=True,
                           current_user=session['user'])

@app.route('/reports')
def history():
    if 'user' not in session:
        return redirect('/')
    return render_template('index.html', reports=PREDICTION_REPORTS, logged_in=True, current_user=session['user'])

@app.route('/download_report', methods=['GET'])
def download_report():
    if 'user' not in session:
        return redirect('/')
        
    patient_name = request.args.get('patient_name', 'Unknown Patient')
    doctor_name = session.get('user', 'Doctor')
    
    report_text = f"""=============================================
HEPATO-AI CLINICAL DIAGNOSTIC REPORT
=============================================
Doctor in Charge : Dr. {doctor_name}
Patient Name     : {patient_name}
=============================================

This report was generated automatically by the 
TCGA Transcriptomic ML Pipeline.

Please refer to the Evaluation History in the portal 
to view specific predictive risk scores.

SIGNATURE: __________________________
          Dr. {doctor_name}
"""
    mem_file = io.BytesIO()
    mem_file.write(report_text.encode('utf-8'))
    mem_file.seek(0)
    
    safe_name = patient_name.replace(' ', '_')
    kw_args = {"as_attachment": True, "mimetype": "text/plain"}
    if 'download_name' in inspect.signature(send_file).parameters:
        kw_args['download_name'] = f"HepatoAI_Report_{safe_name}.txt"
    else:
        kw_args['attachment_filename'] = f"HepatoAI_Report_{safe_name}.txt"
        
    return send_file(mem_file, **kw_args)

@app.route('/view_report/<report_id>')
def view_report(report_id):
    if 'user' not in session:
        return redirect('/')

    found_report = None
    for r in PREDICTION_REPORTS:
        if str(r[0]) == str(report_id):
            found_report = r
            break
            
    if found_report:
        heatmap_img = found_report[5] if len(found_report) > 5 else "gene_heatmap.png"
        roc_img = found_report[6] if len(found_report) > 6 else "roc_curve.png"
        return render_template('index.html', 
                               result=found_report[1], 
                               risk=found_report[2], 
                               level=found_report[3],
                               current_patient=found_report[4],
                               heatmap_image=heatmap_img,
                               roc_image=roc_img,
                               logged_in=True,
                               current_user=session['user'])
                               
    return redirect('/reports')

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5001)