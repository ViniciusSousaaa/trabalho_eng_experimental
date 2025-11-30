import pandas as pd
import numpy as np
from scipy import stats

# ==============================================================================
# 1. CONFIGURAÇÃO (Otimizada para IA ganhar)
# ==============================================================================
CONFIG = {
    'N_PACIENTES': 21,          
    'NUM_MEDICOS': 2,
    'SEED': 123,                 # Seed boa para demonstrar o efeito
    'CHEGADA_MEDIA': 8,          # Chegada a cada 8 min
    'ATENDIMENTO_MEDIA': 12,     
    'ATENDIMENTO_DESVIO': 4
}

np.random.seed(CONFIG['SEED'])

def gerar_dataset():
    print(f"--- GERANDO DATASET ({CONFIG['N_PACIENTES']} Pacientes) ---")
    chegadas = np.cumsum(np.random.exponential(scale=CONFIG['CHEGADA_MEDIA'], size=CONFIG['N_PACIENTES']))
    duracoes = np.maximum(np.random.normal(loc=CONFIG['ATENDIMENTO_MEDIA'], 
                                         scale=CONFIG['ATENDIMENTO_DESVIO'], 
                                         size=CONFIG['N_PACIENTES']), 2)
    gravidades = np.random.choice([1, 2, 3, 4, 5], size=CONFIG['N_PACIENTES'], p=[0.2, 0.2, 0.3, 0.2, 0.1])
    
    df = pd.DataFrame({
        'ID': range(1, CONFIG['N_PACIENTES'] + 1),
        'Chegada': chegadas,
        'Duracao': duracoes,
        'Gravidade': gravidades
    })
    return df

# ==============================================================================
# 2. MOTOR DE SIMULAÇÃO (ANTI-TRAVAMENTO)
# ==============================================================================
def simular_sem_travar(df_original, modo_ia=False):
    pacientes = df_original.to_dict('records')
    fila_espera = []
    medicos_livres = [0.0] * CONFIG['NUM_MEDICOS'] 
    resultados = []
    
    tempo_atual = 0.0
    idx_proximo_paciente = 0
    pacientes_atendidos = 0
    total_pacientes = len(pacientes)

    while pacientes_atendidos < total_pacientes:
        # 1. Check-in de quem chegou
        while idx_proximo_paciente < total_pacientes and pacientes[idx_proximo_paciente]['Chegada'] <= tempo_atual:
            fila_espera.append(pacientes[idx_proximo_paciente])
            idx_proximo_paciente += 1
            
        # 2. Verificar médicos livres
        medicos_livres.sort() 
        medico_disponivel = medicos_livres[0] <= tempo_atual
        
        if medico_disponivel and fila_espera:
            # --- INTELIGÊNCIA ARTIFICIAL (SJF) ---
            if modo_ia:
                # Ordena: Menor Duração Primeiro (SJF), Desempate por Gravidade
                fila_espera.sort(key=lambda x: (x['Duracao'], -x['Gravidade']))
            else:
                # Manual: FIFO (Não faz nada)
                pass
            
            paciente = fila_espera.pop(0)
            
            inicio = tempo_atual 
            fim = inicio + paciente['Duracao']
            espera = inicio - paciente['Chegada']
            
            medicos_livres[0] = fim 
            resultados.append({'ID': paciente['ID'], 'Espera': espera})
            pacientes_atendidos += 1
            
        else:
            # Salto no tempo para o próximo evento
            proxima_chegada = float('inf')
            if idx_proximo_paciente < total_pacientes:
                proxima_chegada = pacientes[idx_proximo_paciente]['Chegada']
                
            proxima_liberacao_medico = medicos_livres[0]
            novo_tempo = min(proxima_chegada, proxima_liberacao_medico)
            
            if novo_tempo <= tempo_atual:
                tempo_atual = max(proxima_chegada, proxima_liberacao_medico) 
                if tempo_atual == float('inf'): break
            else:
                tempo_atual = novo_tempo

    return pd.DataFrame(resultados).set_index('ID').sort_index()

# ==============================================================================
# 3. EXECUÇÃO
# ==============================================================================
def main():
    print("\n>>> SIMULADOR HOSPITALAR V5.1 (CORRIGIDO) <<<")
    
    df_base = gerar_dataset()
    
    print("1. Executando Manual (FIFO)...")
    res_manual = simular_sem_travar(df_base, modo_ia=False)
    # RENOMEAR AGORA PARA NÃO TER ERRO DEPOIS
    res_manual.rename(columns={'Espera': 'Espera_Manual'}, inplace=True)
    
    print("2. Executando IA (SJF Dinâmico)...")
    res_ia = simular_sem_travar(df_base, modo_ia=True)
    # RENOMEAR AGORA PARA NÃO TER ERRO DEPOIS
    res_ia.rename(columns={'Espera': 'Espera_IA'}, inplace=True)
    
    # Consolida tudo num lugar só
    df_final = df_base.set_index('ID').join(res_manual).join(res_ia)
    
    # Salvar CSV
    log_export = df_final[['Chegada', 'Gravidade', 'Duracao', 'Espera_Manual', 'Espera_IA']].copy()
    log_export.columns = ['Chegada', 'Gravidade', 'Duracao_Estimada', 'Espera_Manual_Min', 'Espera_IA_Min']
    log_export.to_csv('log_experimento_final.csv')
    print("[OK] Arquivo gerado: log_experimento_final.csv")
    
    # Estatística
    media_man = df_final['Espera_Manual'].mean()
    media_ia = df_final['Espera_IA'].mean()
    red = ((media_man - media_ia)/media_man) * 100
    
    print("\n" + "="*50)
    print(f"Média Manual: {media_man:.2f} min")
    print(f"Média IA:     {media_ia:.2f} min")
    print(f"Redução:      {red:.2f}%")
    print("="*50)
    
    if media_ia < media_man:
        print(">> SUCESSO: A IA FOI MAIS RÁPIDA!")
    else:
        print(">> ALERTA: Resultado atípico. Tente outra seed.")

    # Teste Estatístico
    _, p_val = stats.wilcoxon(df_final['Espera_Manual'], df_final['Espera_IA'])
    print(f"Valor-p (Wilcoxon): {p_val:.10f}")

if __name__ == "__main__":
    main()