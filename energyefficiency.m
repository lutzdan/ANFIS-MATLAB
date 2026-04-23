load('train.csv'); %carga el archivo

X = [train(:,1:7)];   %las pone todas en una matriz %asignación de datos a las variables x (de la columna 1 a la 6)
y = [train(:,10)];    %asignación de datos a la variable y (con la columna 10)-corresponde a la eficiencia de enegrìa en el procesoenfriamiento

opt = genfisOptions('GridPartition');  %opciones difusas, participacion de rejilla %memoria asociativa difusa
opt.NumMembershipFunctions = [2 2 2 2 2 2 2];     %el numero de funciones de membresia 
opt.InputMembershipFunctionType = ["gbellmf" "gbellmf" "gbellmf" "gbellmf" "gbellmf" "gbellmf" "gbellmf"];    %tipo de funcion a la que se va a meter cada una de los datos en la particion difusa
modelo1 = genfis(X,y,opt);      %para conocer el rango crea el modelo pero aun no se entrena
showfis(modelo1);          %para ver el modelo  

%ENTRENAMIENTO
modelo2 = anfis([X,y], modelo1, 10); %entrena el modelo por medio de anfis 10 generaciones Entrada matriz primeras columnas entrada, y ultima columna etiquetas
showfis(modelo2)    %enseña el modelo

%EVALUACION DEL MODELO CON LOS DATOS ENTRENADOS
testoutput = evalfis(X, modelo2); 
compara = [testoutput y]; %genera una matriz de comparacion de valores
                                     %obtenidos contra deseados
plot(compara);                       %plotea el resultado
title('Comparacion de salidas');
xlabel('Muestra');
ylabel('Eficiencia (?');
legend('Difusa','Esperada','F-T');  %F-T??
display('pulse una tecla para continuar...');
pause

error=testoutput-y;         %calcula el error como la diferencia de la salida obtenida y la salida esperada                                       %contra la deseada

comparae = [abs(error)];
plot(comparae);                       %plotea el resultado
title('Comparacion de errores');
xlabel('Muestras');
ylabel('Error de Eficiencia');
legend('Difuso','F-T');     %F-T??
display('pulse una tecla para continuar...');
pause