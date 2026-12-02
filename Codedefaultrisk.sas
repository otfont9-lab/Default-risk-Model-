/*================================================================
   TREBALL: Avaluació de risc de crèdit
   AUTOR: [el teu nom]
   DATA: [data]
   DESCRIPCIÓ: Pipeline complet de ML per a predicció de default
              (regressió logística + random forest)
   ESTRUCTURA:
     1. Importació
     2. Preprocessament (imputació + feature engineering)
     3. Divisió train/test
     4. Modelització (logística + RF)
     5. Avaluació sobre test
     6. Exportació de resultats
================================================================*/

/*================================================================
  1. IMPORTACIÓ DE DADES
================================================================*/


proc import file="/home/u64625318/MMIF/bad (3).xls" 
out=BAD1 dbms=xls replace;
sheet="dades";
getnames=yes;
run;

/*================================================================
  2. PREPROCESSAMENT
================================================================*/

/*----------------------------------------------------------------
  2.1 Imputació i tractament de missings
  Objectiu: imputar NA, crear flags de missing, tractar categories
  Entrada: BAD1
  Sortida: preprocessed_bad
----------------------------------------------------------------*/

/*Nota: els flags *_is_missing capturen que el fet de tenir un NA en si mateix pot ser informatiu de risc*/

data bad2; 	
set bad1;
if YOJ=. then YOJ=0;
if DEROG=. then DEROG=-1;
if CLAGE=. then clage_is_missing=1 ; else  clage_is_missing = 0 ;
if DELINQ=. then delinq_is_missing=1; else delinq_is_missing = 0 ; 
if NINQ=. then ninq_is_missing=1; else ninq_is_missing= 0 ; 
if CLNO=. then clno_is_missing=1; else clno_is_missing=0 ;

if JOB="" then JOB = "Missing";
if REASON="" then REASON = "Missing";

run;

/*Imputem per la mediana les variables numèriques contínues que han quedat amb NA */

proc stdize data=bad2 out=preprocessed_bad method=median reponly;
   VAR MORTDUE VALUE DEBTINC CLAGE 	;
run;

proc means data=preprocessed_bad;
run;

/*----------------------------------------------------------------
  2.2 Feature engineering
  Objectiu: crear variables derivades de risc / Feature Engineering,que representin una red flag per a potencials morosos
  Entrada: preprocessed_bad
  Sortida: important_features
----------------------------------------------------------------*/


data important_features;
set  preprocessed_bad;
	log_loan = log(Loan +1 );
	RISK_SCORE = coalesce(DELINQ, 0) * coalesce(NINQ, 0);
if VALUE>0 THEN DO ;
	LTV = LOAN/VALUE ;  							/*Representa la ràtio entre el préstec demanat i l'aval. Un valor de ràtio gran representa molt rissc pel banc */
	CLTV = (LOAN + MORTDUE)/ VALUE   ; 					/*És una extensió del LTV, el numerador és la suma de tots els deutes (hipotecari + préstec) del client amb el banc*/
	EQUITY = VALUE - MORTDUE ;
	log_value = log(VALUE)	;			/*El valor net que té el client sobre la seva propietat*/ 
	end ; 
if CLNO>0 THEN DO ; 
	DELINQ_RATIO = DELINQ/CLNO; 				/*Nombre d'impagaments  per línes de crèdit obert del cient*/
	DEROG_RATIO = DEROG/CLNO ; 					/* Registres derogatoris per línia */
	end;
run;



/*================================================================
  3. DIVISIÓ TRAIN / TEST 
================================================================*/
/* Objectiu: Dividir les dades en train test d'una forma reproduïble per a tots els algoritmes de Machine Learning que s'usaran*/
/* Entrada: important_features */
/* Sortida: important_features (amb variable split) */

data important_features;
    set important_features;
    if ranuni(12345) <= 0.7 then split = "TRAIN";
    else split = "TEST";
run;

proc freq data=important_features;
    tables split;
run;

/*==============================================================
  4. MODELITZACIÓ
================================================================*/

/*----------------------------------------------------------------
  4.1 Regressió logística
  Objectiu: ajustar el model amb stepwise NOMÉS sobre TRAIN
  Entrada: important_features (TRAIN)
  Sortida: model_logistic (model guardat)
----------------------------------------------------------------*/

proc logistic data= important_features(where=(split='TRAIN'))
descending outmodel= model_logistic ;
CLASS JOB reason / param= ref;

model BAD = JOB REASON log_loan log_value  MORTDUE VALUE DEBTINC CLAGE DELINQ NINQ 
			LTV DEROG_RATIO DELINQ_RATIO RISK_SCORE 
			/selection=stepwise slentry = 0.1 slstay = 0.1  ; 	
	run ; 
	
proc logistic inmodel =model_logistic ; 
score data = important_features(where=(split = 'TEST'))
	out = bad_predicted_test ;
run ; 

data bad_predicted_test;
    set bad_predicted_test;
    prob_default = P_BAD1;   
run;

proc contents data=bad_predicted_test; run;


/*----------------------------------------------------------------
  4.2 Random Forest
  Objectiu: entrenar el RF sobre TRAIN i puntuar TEST
  Entrada: important_features (TRAIN)
  Sortida: scored_rf_test
----------------------------------------------------------------*/
/* 4.2 Random Forest: entrenar amb TOT el dataset i puntuar */

proc hpforest data=important_features
    maxtrees=150 maxdepth=12 leafsize=10 seed=12345
    trainfraction=0.7
    score out=scored_rf_all;
    TARGET BAD / level=binary;
    INPUT LOAN MORTDUE VALUE DELINQ DEROG CLAGE NINQ CLNO DEBTINC
          LTV CLTV EQUITY DEROG_RATIO DELINQ_RATIO RISK_SCORE
          log_loan log_value / level=interval;
    INPUT JOB REASON clage_is_missing delinq_is_missing ninq_is_missing
          / level=nominal;
    INPUT split / level=nominal;   /* perquè split es mantingui a la sortida */
run;

/* ARa fer un split test */
data scored_rf_test;
    set scored_rf_all(where=(split='TEST'));
run;




/*================================================================
  5. AVALUACIÓ SOBRE TEST
================================================================*/

/*----------------------------------------------------------------
  5.1 AUC i corbes ROC
----------------------------------------------------------------*/
/*Corbes Roc i valor ROC-AUC pels dos models*/

/* Important: avaluem NOMÉS sobre TEST (no sobre tot el dataset).
   Això dona una AUC honesta del rendiment del model */

title 'ROC i AUC - Regressió Logística (TEST)';
	proc logistic data = bad_predicted_test  descending;
	model BAD =P_1 ; 
	roc ; 
run; 

/* Nota: 'descending' indica que modelitzem P(BAD=1), és a dir,
   la probabilitat de default (l'esdeveniment d'interès). */


title 'ROC i AUC - Random Forest (Test)' ; 
	proc  logistic data = scored_rf_test;
	model BAD =P_BAD1;
	roc;
run ; 
	

/*----------------------------------------------------------------
  5.2 Mètriques per llindar - Logística
----------------------------------------------------------------*/

data metrics_logistic;
    set bad_predicted_test;
    
    array th[7] _temporary_ (0 0.05 0.1 0.15 0.2 0.25 0.3);
    do i=1 to dim(th);
        llindar = th[i];
        if P_1>= llindar then pred_bad = 1; else pred_bad = 0;
        TP = (pred_bad = 1 AND BAD = 1);
        FP = (pred_bad = 1 AND BAD = 0); 
        TN = (pred_bad = 0 AND BAD = 0); 
        FN = (pred_bad = 0 AND BAD = 1); 
        output;
    end;
run;




proc sql;
    create table metriques_logistic_res as
    select llindar,
           sum(TP) as True_Positives,
           sum(FP) as False_Positives,
           sum(TN) as True_Negatives,
           sum(FN) as False_Negatives,
           sum(TP) / (sum(TP) + sum(FP)) as precision,
           sum(TP) / (sum(TP) + sum(FN)) as recall
    from metrics_logistic
    GROUP BY llindar
    ORDER BY llindar;
quit;


/*----------------------------------------------------------------
 5.3 Mètriques per llindar - Random Forest
----------------------------------------------------------------*/
data metrics_rf_test;
set scored_rf_test;  
prob_default = P_BAD1 ;
array   th[7] _temporary_(0 0.05 0.1 0.15 0.2 0.25 0.3);

do i=1 to dim(th); 
	llindar = th[i];	
	if prob_default>=llindar then pred_bad =1; else pred_bad = 0 ; 
	 TP = (pred_bad = 1 and BAD =1); 
	 FP = (pred_bad = 1 and BAD = 0 );
	 TN = (pred_bad=0 and BAD = 0);
	 FN = ( pred_bad = 0 and BAD = 1 );
	 output; 
	end;
run;

proc sql; 

create table metriques_rf_res AS 

select llindar , 

SUM(TP) AS True_positives, 
SUM(FP) AS False_positives , 
SUM(TN) AS True_negatives , 
SUM(FN) AS False_negatives , 
SUM(TP)/( SUM(TP) + SUM(FP)) as precision,
SUM(TP)/ (SUM(TP)  + SUM(FN)) as recall

from metrics_rf_test 
group by llindar
order by llindar ;
quit;


/*================================================================
  6. EXPORTACIÓ DE RESULTATS
================================================================*/

/* Obrir fitxer RTF per a l'informe */
ods rtf file="/home/u64625318/MMIF/resultats_informe.rtf"
         style=statistical;

title "Mètriques per llindar - Logística (TEST)";
proc print data=metriques_logistic_res; run;

title "Mètriques per llindar - Random Forest (TEST)";
proc print data=metriques_rf_res; run;

title;
ods rtf close;



